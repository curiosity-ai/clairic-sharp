using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Clairic.Text;

/// <summary>A token and the UTF-16 range of the source text it came from.</summary>
public readonly record struct TokenSpan(int Id, int Start, int End);

/// <summary>
/// The Qwen3.5 tokenizer (<c>tokenizer.json</c>): added-token extraction, NFC normalization, the Qwen pre-tokenizer
/// pattern, byte-level mapping and BPE merges, with character offsets. Matches the Hugging Face <c>tokenizers</c>
/// fast tokenizer the reference runtime uses.
/// </summary>
public sealed class QwenTokenizer
{
    private readonly Dictionary<string, int>                    _vocab;
    private readonly string[]                                   _idToToken;
    private readonly Dictionary<(string, string), int>          _ranks;
    private readonly (string Content, int Id, bool Special)[]   _added;
    private readonly Dictionary<string, int>                    _addedIds;
    private readonly Dictionary<string, int[]>                  _cache = new(StringComparer.Ordinal);
    private readonly Lock                                       _cacheLock = new();

    private static readonly char[]                              ByteToChar = BuildByteToChar();
    private static readonly Dictionary<char, byte>              CharToByte = ByteToChar.Select((c, b) => (c, b)).ToDictionary(p => p.c, p => (byte)p.b);

    private QwenTokenizer(Dictionary<string, int> vocab, List<(string, string)> merges, List<(string Content, int Id, bool Special)> added)
    {
        _vocab = vocab;
        _ranks = new Dictionary<(string, string), int>(merges.Count);
        for (int i = 0; i < merges.Count; i++) _ranks.TryAdd(merges[i], i);
        _added    = added.OrderByDescending(a => a.Content.Length).ToArray();
        _addedIds = added.ToDictionary(a => a.Content, a => a.Id, StringComparer.Ordinal);

        var size = Math.Max(vocab.Values.DefaultIfEmpty(-1).Max(), added.Select(a => a.Id).DefaultIfEmpty(-1).Max()) + 1;
        _idToToken = new string[size];
        foreach (var (token, id) in vocab) _idToToken[id] = token;
        foreach (var (content, id, _) in added) _idToToken[id] = content;
    }

    public int VocabularySize => _idToToken.Length;

    public static QwenTokenizer FromFile(string path)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(path));
        var model = document.RootElement.GetProperty("model");
        if (model.GetProperty("type").GetString() != "BPE") throw new InvalidDataException("Expected a BPE tokenizer");

        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var entry in model.GetProperty("vocab").EnumerateObject()) vocab[entry.Name] = entry.Value.GetInt32();

        var merges = new List<(string, string)>();
        foreach (var merge in model.GetProperty("merges").EnumerateArray())
        {
            if (merge.ValueKind == JsonValueKind.Array)
            {
                merges.Add((merge[0].GetString()!, merge[1].GetString()!));
            }
            else
            {
                var text  = merge.GetString()!;
                var space = text.IndexOf(' ', 1);
                merges.Add((text[..space], text[(space + 1)..]));
            }
        }

        var added = new List<(string, int, bool)>();
        foreach (var token in document.RootElement.GetProperty("added_tokens").EnumerateArray())
        {
            added.Add((token.GetProperty("content").GetString()!, token.GetProperty("id").GetInt32(), token.GetProperty("special").GetBoolean()));
        }

        // transformers also registers the added tokens tokenizer_config.json declares (Qwen3.5's audio/tts markers).
        var config = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, "tokenizer_config.json");
        if (File.Exists(config))
        {
            using var configDocument = JsonDocument.Parse(File.ReadAllBytes(config));
            if (configDocument.RootElement.TryGetProperty("added_tokens_decoder", out var decoder))
            {
                foreach (var entry in decoder.EnumerateObject())
                {
                    var id = int.Parse(entry.Name, System.Globalization.CultureInfo.InvariantCulture);
                    if (added.Any(a => a.Item2 == id) || vocab.ContainsValue(id)) continue;
                    added.Add((entry.Value.GetProperty("content").GetString()!, id, entry.Value.TryGetProperty("special", out var special) && special.GetBoolean()));
                }
            }
        }

        return new QwenTokenizer(vocab, merges, added);
    }

    /// <summary>The id of a vocabulary or added token.</summary>
    public int TokenToId(string token)
    {
        if (_addedIds.TryGetValue(token, out var id)) return id;
        if (_vocab.TryGetValue(token, out id)) return id;
        throw new KeyNotFoundException($"'{token}' is not a token");
    }

    public string IdToToken(int id) => _idToToken[id];

    public bool IsSpecial(int id) => _added.Any(a => a.Id == id && a.Special);

    /// <summary>Token ids of <paramref name="text"/> (no BOS/EOS is added: Qwen adds none).</summary>
    public int[] Encode(string text, bool splitSpecialTokens = false)
        => EncodeWithOffsets(text, splitSpecialTokens).Select(t => t.Id).ToArray();

    /// <summary>
    /// Tokens with UTF-16 offsets into <paramref name="text"/>. With <paramref name="splitSpecialTokens"/> the special
    /// added tokens (<c>&lt;|im_start|&gt;</c> and friends) are tokenized as plain text; non-special added tokens still match.
    /// </summary>
    public List<TokenSpan> EncodeWithOffsets(string text, bool splitSpecialTokens = false)
    {
        var result = new List<TokenSpan>();
        int start  = 0;
        int i      = 0;
        while (i < text.Length)
        {
            var next = text.IndexOf('<', i);
            if (next < 0) break;
            var matched = MatchAdded(text, next, splitSpecialTokens);
            if (matched is { } token)
            {
                EncodeSegment(text, start, next, result);
                result.Add(new TokenSpan(token.Id, next, next + token.Content.Length));
                i = start = next + token.Content.Length;
            }
            else
            {
                i = next + 1;
            }
        }

        EncodeSegment(text, start, text.Length, result);
        return result;
    }

    private (string Content, int Id)? MatchAdded(string text, int position, bool splitSpecial)
    {
        foreach (var (content, id, special) in _added)
        {
            if (special && splitSpecial) continue;
            if (string.CompareOrdinal(text, position, content, 0, content.Length) == 0) return (content, id);
        }

        return null;
    }

    private void EncodeSegment(string text, int start, int end, List<TokenSpan> output)
    {
        if (end <= start) return;
        var segment = text.Substring(start, end - start);
        if (segment.IsNormalized(NormalizationForm.FormC))
        {
            EncodeNormalized(segment, start, null, output);
            return;
        }

        // Normalize piecewise (a base character and its marks at a time) so every normalized character keeps the
        // source range it came from.
        var builder = new StringBuilder();
        var map     = new List<(int Start, int End)>();
        int p       = 0;
        while (p < segment.Length)
        {
            int q = p + (char.IsSurrogatePair(segment, p) ? 2 : 1);
            while (q < segment.Length && IsCombining(segment, q)) q += char.IsSurrogatePair(segment, q) ? 2 : 1;
            var original = segment[p..q];
            var piece    = original.Normalize(NormalizationForm.FormC);
            builder.Append(piece);

            // As tokenizers aligns a transform: the k-th normalized character keeps the k-th source character's range
            // (a composed character takes its base's), characters past the source's end the last one's.
            for (int k = 0; k < piece.Length; k++)
            {
                var source = Math.Min(k, original.Length - 1);
                if (char.IsLowSurrogate(original[source]) && source > 0) source--;
                var width  = char.IsSurrogatePair(original, source) ? 2 : 1;
                map.Add((start + p + source, start + p + source + width));
            }

            p = q;
        }

        EncodeNormalized(builder.ToString(), start, map, output);
    }

    private static bool IsCombining(string text, int index)
    {
        var category = CharUnicodeInfo.GetUnicodeCategory(text, index);
        return category is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark;
    }

    private void EncodeNormalized(string text, int offset, List<(int Start, int End)>? map, List<TokenSpan> output)
    {
        foreach (var (pieceStart, pieceEnd) in PreTokenize(text))
        {
            var piece = text.AsSpan(pieceStart, pieceEnd - pieceStart);
            var bytes = Encoding.UTF8.GetBytes(piece.ToString());

            // byteChar[b] = UTF-16 index (within the piece) of the character that byte b belongs to.
            var byteChar = new int[bytes.Length];
            int b = 0;
            for (int c = 0; c < piece.Length;)
            {
                int width = char.IsSurrogatePair(piece[c], c + 1 < piece.Length ? piece[c + 1] : '\0') ? 2 : 1;
                var count = Encoding.UTF8.GetByteCount(piece.Slice(c, width));
                for (int k = 0; k < count; k++) byteChar[b++] = c;
                c += width;
            }

            var mapped = new char[bytes.Length];
            for (int k = 0; k < bytes.Length; k++) mapped[k] = ByteToChar[bytes[k]];
            var ids = Bpe(new string(mapped));

            int position = 0;
            foreach (var id in ids)
            {
                var length    = _idToToken[id].Length;
                var firstChar = byteChar[position];
                var lastChar  = byteChar[position + length - 1];
                var lastWidth = char.IsHighSurrogate(piece[lastChar]) && lastChar + 1 < piece.Length ? 2 : 1;
                int s = pieceStart + firstChar, e = pieceStart + lastChar + lastWidth;
                if (map is null) output.Add(new TokenSpan(id, offset + s, offset + e));
                else output.Add(new TokenSpan(id, map[s].Start, map[e - 1].End));
                position += length;
            }
        }
    }

    private int[] Bpe(string word)
    {
        lock (_cacheLock)
        {
            if (_cache.TryGetValue(word, out var cached)) return cached;
        }

        var parts = new List<string>(word.Length);
        foreach (var c in word) parts.Add(c.ToString());
        while (parts.Count > 1)
        {
            int best = -1, bestRank = int.MaxValue;
            for (int i = 0; i < parts.Count - 1; i++)
            {
                if (_ranks.TryGetValue((parts[i], parts[i + 1]), out var rank) && rank < bestRank)
                {
                    bestRank = rank;
                    best     = i;
                }
            }

            if (best < 0) break;
            var (left, right) = (parts[best], parts[best + 1]);
            var merged        = new List<string>(parts.Count);
            for (int i = 0; i < parts.Count; i++)
            {
                if (i < parts.Count - 1 && parts[i] == left && parts[i + 1] == right)
                {
                    merged.Add(left + right);
                    i++;
                }
                else
                {
                    merged.Add(parts[i]);
                }
            }

            parts = merged;
        }

        var ids = new int[parts.Count];
        for (int i = 0; i < parts.Count; i++)
        {
            if (!_vocab.TryGetValue(parts[i], out ids[i])) throw new InvalidDataException($"BPE produced unknown token '{parts[i]}'");
        }

        lock (_cacheLock)
        {
            if (_cache.Count > 200_000) _cache.Clear();
            _cache[word] = ids;
        }

        return ids;
    }

    /// <summary>Decodes ids to text (byte-level, invalid UTF-8 replaced with U+FFFD as Python's <c>errors="replace"</c>).</summary>
    public string Decode(IEnumerable<int> ids, bool skipSpecialTokens = false)
    {
        var text  = new StringBuilder();
        var bytes = new List<byte>();
        foreach (var id in ids)
        {
            var added = _added.FirstOrDefault(a => a.Id == id);
            if (added.Content is not null)
            {
                Flush();
                if (!(skipSpecialTokens && added.Special)) text.Append(added.Content);
                continue;
            }

            foreach (var c in _idToToken[id]) bytes.Add(CharToByte[c]);
        }

        Flush();
        return text.ToString();

        void Flush()
        {
            if (bytes.Count == 0) return;
            text.Append(Encoding.UTF8.GetString(bytes.ToArray()));
            bytes.Clear();
        }
    }

    /// <summary>The raw bytes a token stands for (empty for added tokens).</summary>
    public byte[] TokenBytes(int id)
    {
        if (_addedIds.ContainsValue(id)) return Encoding.UTF8.GetBytes(_idToToken[id]);
        var token = _idToToken[id];
        var bytes = new byte[token.Length];
        for (int i = 0; i < token.Length; i++) bytes[i] = CharToByte[token[i]];
        return bytes;
    }

    public bool IsAddedToken(int id) => _addedIds.ContainsValue(id);

    // GPT-2's bytes_to_unicode: printable bytes map to themselves, the rest to U+0100 onwards.
    private static char[] BuildByteToChar()
    {
        var map = new char[256];
        var printable = new List<int>();
        for (int b = '!'; b <= '~'; b++) printable.Add(b);
        for (int b = 0xA1; b <= 0xAC; b++) printable.Add(b);
        for (int b = 0xAE; b <= 0xFF; b++) printable.Add(b);
        int n = 0;
        for (int b = 0; b < 256; b++) map[b] = printable.Contains(b) ? (char)b : (char)(256 + n++);
        return map;
    }

    // --- Pre-tokenizer ----------------------------------------------------------------------------------------------
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    // evaluated over code points with the regex engine's leftmost-alternative semantics.

    private enum Kind : byte { Letter, Mark, Number, Space, Newline, Other }

    internal static List<(int Start, int End)> PreTokenize(string text)
    {
        // Code points with their UTF-16 starts.
        var starts = new List<int>(text.Length + 1);
        var kinds  = new List<Kind>(text.Length);
        var lower  = new List<int>(text.Length);
        for (int i = 0; i < text.Length;)
        {
            var rune = Rune.GetRuneAt(text, i);
            starts.Add(i);
            kinds.Add(Classify(rune));
            lower.Add(rune.Value < 128 ? char.ToLowerInvariant((char)rune.Value) : -1);
            i += rune.Utf16SequenceLength;
        }

        starts.Add(text.Length);
        var n      = kinds.Count;
        var pieces = new List<(int, int)>();
        int p      = 0;
        while (p < n)
        {
            var end = Match(p);
            pieces.Add((starts[p], starts[end]));
            p = end;
        }

        return pieces;

        bool IsWhite(int i)  => kinds[i] is Kind.Space or Kind.Newline;
        bool IsLM(int i)     => kinds[i] is Kind.Letter or Kind.Mark;
        bool IsOther(int i)  => kinds[i] == Kind.Other;

        int Match(int i)
        {
            // 1. contractions
            if (text[starts[i]] == '\'' && i + 1 < n)
            {
                var c1 = lower[i + 1];
                if (c1 is 's' or 't' or 'm' or 'd') return i + 2;
                if (i + 2 < n)
                {
                    var c2 = lower[i + 2];
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return i + 3;
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            {
                var k = kinds[i];
                if (k is not (Kind.Letter or Kind.Number or Kind.Newline) && i + 1 < n && IsLM(i + 1))
                {
                    int j = i + 1;
                    while (j < n && IsLM(j)) j++;
                    return j;
                }

                if (IsLM(i))
                {
                    int j = i;
                    while (j < n && IsLM(j)) j++;
                    return j;
                }
            }

            // 3. \p{N}
            if (kinds[i] == Kind.Number) return i + 1;

            // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            {
                int j = i;
                if (text[starts[i]] == ' ' && i + 1 < n && IsOther(i + 1)) j = i + 1;
                if (IsOther(j))
                {
                    while (j < n && IsOther(j)) j++;
                    while (j < n && kinds[j] == Kind.Newline) j++;
                    return j;
                }
            }

            if (IsWhite(i))
            {
                int run = i;
                while (run < n && IsWhite(run)) run++;

                // 5. \s*[\r\n]+
                for (int k = run - 1; k >= i; k--)
                {
                    if (kinds[k] == Kind.Newline) return k + 1;
                }

                // 6. \s+(?!\S)
                if (run == n) return run;
                if (run - 1 > i) return run - 1;

                // 7. \s+
                return run;
            }

            return i + 1;
        }
    }

    private static Kind Classify(Rune rune)
    {
        if (rune.Value is '\r' or '\n') return Kind.Newline;
        if (Rune.IsWhiteSpace(rune)) return Kind.Space;
        return Rune.GetUnicodeCategory(rune) switch
        {
            UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
                or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter => Kind.Letter,
            UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark => Kind.Mark,
            UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber => Kind.Number,
            _ => Kind.Other,
        };
    }
}
