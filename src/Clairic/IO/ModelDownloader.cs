using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;

namespace Clairic.IO;

/// <summary>Progress of a <see cref="ModelDownloader"/> run.</summary>
public readonly record struct DownloadProgress(string File, long Received, long Total, int FileIndex, int FileCount);

/// <summary>
/// Downloads a Hugging Face model repository (by default <c>Cloudflare/clairic-flash</c>) into a local folder.
/// <list type="bullet">
/// <item>Lists the files of a pinned revision through <c>/api/models/{repo}/revision/{rev}?blobs=true</c>.</item>
/// <item>Resumes partial downloads with HTTP range requests (<c>.partial</c> files), retries with back-off.</item>
/// <item>Verifies every LFS file against the SHA-256 the hub publishes, and every file against its size.</item>
/// <item>Skips files already present with the right size and hash (recorded in <c>.clairic-download.json</c>).</item>
/// </list>
/// <c>HF_TOKEN</c> is sent when set; <c>HF_ENDPOINT</c> replaces https://huggingface.co.
/// </summary>
public sealed class ModelDownloader : IDisposable
{
    public const string DefaultRepository = "Cloudflare/clairic-flash";

    /// <summary>The files inference needs; the Python runtime and the vocab/merges duplicates are skipped.</summary>
    public static readonly string[] RequiredPatterns =
    [
        "config.json", "generation_config.json", "model.safetensors.index.json", "model.safetensors-*.safetensors",
        "clair_head.safetensors", "clair_head_config.json", "tokenizer.json", "tokenizer_config.json",
        "preprocessor_config.json", "chat_template.jinja", "LICENSE", "README.md",
    ];

    private const string ManifestName = ".clairic-download.json";

    private readonly HttpClient _http;
    private readonly string     _endpoint;

    public ModelDownloader(HttpClient? http = null, string? endpoint = null, string? token = null)
    {
        _http     = http ?? new HttpClient(new HttpClientHandler { AutomaticDecompression = DecompressionMethods.None }) { Timeout = Timeout.InfiniteTimeSpan };
        _endpoint = (endpoint ?? Environment.GetEnvironmentVariable("HF_ENDPOINT") ?? "https://huggingface.co").TrimEnd('/');
        token   ??= Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrEmpty(token)) _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", token);
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("clairic-sharp/1.0");
    }

    public sealed record RemoteFile(string Path, long Size, string? Sha256);

    /// <summary>Lists the repository's files at <paramref name="revision"/> and the commit it resolved to.</summary>
    public async Task<(string Commit, IReadOnlyList<RemoteFile> Files)> ListAsync(string repository, string revision = "main", CancellationToken cancellation = default)
    {
        var url = $"{_endpoint}/api/models/{repository}/revision/{Uri.EscapeDataString(revision)}?blobs=true";
        using var response = await _http.GetAsync(url, cancellation).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        using var document = JsonDocument.Parse(await response.Content.ReadAsByteArrayAsync(cancellation).ConfigureAwait(false));
        var commit = document.RootElement.GetProperty("sha").GetString()!;
        var files  = new List<RemoteFile>();
        foreach (var sibling in document.RootElement.GetProperty("siblings").EnumerateArray())
        {
            var path = sibling.GetProperty("rfilename").GetString()!;
            var size = sibling.TryGetProperty("size", out var s) ? s.GetInt64() : -1;
            string? sha = null;
            if (sibling.TryGetProperty("lfs", out var lfs) && lfs.ValueKind == JsonValueKind.Object) sha = lfs.GetProperty("sha256").GetString();
            files.Add(new RemoteFile(path, size, sha));
        }

        return (commit, files);
    }

    public static bool IsRequired(string path) => RequiredPatterns.Any(pattern => Matches(pattern, path));

    private static bool Matches(string pattern, string path)
    {
        var star = pattern.IndexOf('*');
        if (star < 0) return pattern == path;
        return path.Length >= pattern.Length - 1 && path.StartsWith(pattern[..star], StringComparison.Ordinal) && path.EndsWith(pattern[(star + 1)..], StringComparison.Ordinal);
    }

    /// <summary>Downloads the files inference needs (or every file with <paramref name="all"/>) into <paramref name="directory"/>.</summary>
    public async Task<string> DownloadAsync(
        string                      directory,
        string                      repository  = DefaultRepository,
        string                      revision    = "main",
        bool                        all         = false,
        IProgress<DownloadProgress>? progress    = null,
        CancellationToken           cancellation = default)
    {
        Directory.CreateDirectory(directory);
        var (commit, files) = await ListAsync(repository, revision, cancellation).ConfigureAwait(false);
        var selected = files.Where(f => all || IsRequired(f.Path)).ToList();
        var manifest = ReadManifest(directory);

        for (int i = 0; i < selected.Count; i++)
        {
            var file   = selected[i];
            var target = Path.Combine(directory, file.Path.Replace('/', Path.DirectorySeparatorChar));
            var key    = file.Sha256 ?? $"size:{file.Size}";
            if (File.Exists(target) && new FileInfo(target).Length == file.Size && manifest.TryGetValue(file.Path, out var known) && known == key)
            {
                progress?.Report(new DownloadProgress(file.Path, file.Size, file.Size, i, selected.Count));
                continue;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            var url = $"{_endpoint}/{repository}/resolve/{commit}/{string.Join('/', file.Path.Split('/').Select(Uri.EscapeDataString))}";
            await DownloadFileAsync(url, target, file, i, selected.Count, progress, cancellation).ConfigureAwait(false);
            manifest[file.Path] = key;
            WriteManifest(directory, manifest);
        }

        return commit;
    }

    private async Task DownloadFileAsync(string url, string target, RemoteFile file, int index, int count, IProgress<DownloadProgress>? progress, CancellationToken cancellation)
    {
        var partial = target + ".partial";
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                var existing = File.Exists(partial) ? new FileInfo(partial).Length : 0;
                if (file.Size >= 0 && existing > file.Size) existing = 0;
                using var request = new HttpRequestMessage(HttpMethod.Get, url);
                if (existing > 0) request.Headers.Range = new RangeHeaderValue(existing, null);
                using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellation).ConfigureAwait(false);
                if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable) existing = file.Size;
                else
                {
                    response.EnsureSuccessStatusCode();
                    if (existing > 0 && response.StatusCode != HttpStatusCode.PartialContent) existing = 0;
                    await using var stream = await response.Content.ReadAsStreamAsync(cancellation).ConfigureAwait(false);
                    await using var output = new FileStream(partial, existing > 0 ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20, useAsync: true);
                    var buffer   = new byte[1 << 20];
                    var received = existing;
                    var last     = DateTime.UtcNow;
                    int read;
                    while ((read = await stream.ReadAsync(buffer, cancellation).ConfigureAwait(false)) > 0)
                    {
                        await output.WriteAsync(buffer.AsMemory(0, read), cancellation).ConfigureAwait(false);
                        received += read;
                        if ((DateTime.UtcNow - last).TotalMilliseconds > 500)
                        {
                            progress?.Report(new DownloadProgress(file.Path, received, file.Size, index, count));
                            last = DateTime.UtcNow;
                        }
                    }
                }

                var length = new FileInfo(partial).Length;
                if (file.Size >= 0 && length != file.Size) throw new IOException($"'{file.Path}' is {length} bytes, expected {file.Size}");
                if (file.Sha256 is not null)
                {
                    var actual = await HashAsync(partial, cancellation).ConfigureAwait(false);
                    if (!actual.Equals(file.Sha256, StringComparison.OrdinalIgnoreCase))
                    {
                        File.Delete(partial);
                        throw new InvalidDataException($"'{file.Path}' failed its SHA-256 check");
                    }
                }

                File.Move(partial, target, overwrite: true);
                progress?.Report(new DownloadProgress(file.Path, length, file.Size, index, count));
                return;
            }
            catch (Exception error) when (attempt < 5 && error is HttpRequestException or IOException && !cancellation.IsCancellationRequested)
            {
                await Task.Delay(TimeSpan.FromSeconds(Math.Pow(2, attempt)), cancellation).ConfigureAwait(false);
            }
        }
    }

    public static async Task<string> HashAsync(string path, CancellationToken cancellation = default)
    {
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        var hash = await SHA256.HashDataAsync(stream, cancellation).ConfigureAwait(false);
        return Convert.ToHexStringLower(hash);
    }

    private static Dictionary<string, string> ReadManifest(string directory)
    {
        var path = Path.Combine(directory, ManifestName);
        if (!File.Exists(path)) return new Dictionary<string, string>(StringComparer.Ordinal);
        return JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path)) ?? new Dictionary<string, string>(StringComparer.Ordinal);
    }

    private static void WriteManifest(string directory, Dictionary<string, string> manifest)
        => File.WriteAllText(Path.Combine(directory, ManifestName), JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

    public void Dispose() => _http.Dispose();
}
