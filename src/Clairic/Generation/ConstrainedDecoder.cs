using Clairic.Text;

namespace Clairic.Generation;

/// <summary>
/// The tokenizer's vocabulary as a byte trie, so the tokens a grammar state allows are found by one walk that
/// prunes every branch the automaton rejects. As in xgrammar, added tokens (chat markers and the like) are matched by
/// their text like any other token; only the stop token is left out, since it is allowed exactly when the grammar is
/// complete.
/// </summary>
public sealed class TokenTrie
{
    private readonly int[]  _firstChild;
    private readonly int[]  _nextSibling;
    private readonly byte[] _label;
    private readonly int[]  _token;

    public TokenTrie(QwenTokenizer tokenizer, int stopToken)
    {
        var children = new List<Dictionary<byte, int>> { new() };
        var tokens   = new List<int> { -1 };
        var labels   = new List<byte> { 0 };
        for (int id = 0; id < tokenizer.VocabularySize; id++)
        {
            if (id == stopToken || tokenizer.IdToToken(id) is null) continue;
            var node = 0;
            foreach (var b in tokenizer.TokenBytes(id))
            {
                if (!children[node].TryGetValue(b, out var child))
                {
                    child = children.Count;
                    children.Add([]);
                    tokens.Add(-1);
                    labels.Add(b);
                    children[node][b] = child;
                }

                node = child;
            }

            tokens[node] = id;
        }

        var count = children.Count;
        _firstChild  = new int[count];
        _nextSibling = new int[count];
        _label       = labels.ToArray();
        _token       = tokens.ToArray();
        Array.Fill(_firstChild, -1);
        Array.Fill(_nextSibling, -1);
        for (int node = 0; node < count; node++)
        {
            int previous = -1;
            foreach (var (_, child) in children[node].OrderBy(p => p.Key))
            {
                if (previous < 0) _firstChild[node] = child;
                else _nextSibling[previous] = child;
                previous = child;
            }
        }
    }

    public int Nodes => _label.Length;

    /// <summary>Calls <paramref name="allowed"/> for every vocabulary token the automaton can read from <paramref name="state"/>.</summary>
    public void Walk(ByteAutomaton automaton, int state, Action<int, int> allowed)
    {
        var stack = new Stack<(int Node, int State)>();
        for (var child = _firstChild[0]; child >= 0; child = _nextSibling[child]) stack.Push((child, state));
        while (stack.Count > 0)
        {
            var (node, from) = stack.Pop();
            var to = automaton.Next(from, _label[node]);
            if (to == ByteAutomaton.Dead) continue;
            if (_token[node] >= 0) allowed(_token[node], to);
            for (var child = _firstChild[node]; child >= 0; child = _nextSibling[child]) stack.Push((child, to));
        }
    }
}

/// <summary>One masked step: the chosen token, its log-probability and the requested tokens' log-probabilities, all under the mask.</summary>
public readonly record struct ConstrainedStep(int Token, double LogProbability, int NextState, bool Stopped, IReadOnlyDictionary<int, double> Scored);

/// <summary>
/// Greedy decoding under a grammar, as the reference's xgrammar logits processor does it: every token the grammar
/// cannot accept is masked to −∞, the stop token is allowed exactly when the grammar is complete, and the
/// log-probabilities reported are those of the masked distribution.
/// </summary>
public sealed class ConstrainedDecoder
{
    private readonly TokenTrie _trie;
    private readonly int       _stopToken;

    public ConstrainedDecoder(TokenTrie trie, int stopToken)
    {
        _trie      = trie;
        _stopToken = stopToken;
    }

    public ConstrainedStep Step(ByteAutomaton grammar, int state, ReadOnlySpan<float> logits, IReadOnlyList<int>? scoreTokens = null)
    {
        var allowed = new List<(int Token, int Next)>(1024);
        _trie.Walk(grammar, state, (token, next) => allowed.Add((token, next)));
        if (grammar.IsAccepting(state)) allowed.Add((_stopToken, state));
        if (allowed.Count == 0) throw new InvalidOperationException("The grammar allows no token");

        var max  = float.NegativeInfinity;
        var best = allowed[0];
        foreach (var candidate in allowed)
        {
            var value = logits[candidate.Token];
            if (value > max || (value == max && candidate.Token < best.Token))
            {
                max  = value;
                best = candidate;
            }
        }

        double sum = 0;
        foreach (var candidate in allowed) sum += Math.Exp(logits[candidate.Token] - max);
        var logSum = max + Math.Log(sum);

        var scored = new Dictionary<int, double>();
        if (scoreTokens is not null)
        {
            var permitted = new HashSet<int>(allowed.Select(a => a.Token));
            foreach (var token in scoreTokens) scored[token] = permitted.Contains(token) ? logits[token] - logSum : double.NegativeInfinity;
        }

        return new ConstrainedStep(best.Token, logits[best.Token] - logSum, best.Next, best.Token == _stopToken, scored);
    }
}
