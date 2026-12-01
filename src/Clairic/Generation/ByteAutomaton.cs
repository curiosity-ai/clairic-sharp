namespace Clairic.Generation;

/// <summary>
/// A byte-level NFA (Thompson construction) with a lazily determinized DFA. Every grammar the runtime constrains
/// generation with — a JSON-schema value, a substring of the source document, a set of literals — is regular, so it
/// compiles to one of these. DFA states are created on demand and their transitions cached.
/// </summary>
public sealed class ByteAutomaton
{
    public const int Dead = -1;

    private readonly List<List<(byte Low, byte High, int To)>> _edges   = [];
    private readonly List<List<int>>                           _epsilon = [];
    private readonly HashSet<int>                              _accept  = [];

    private readonly List<int[]>          _dfaStates = [];
    private readonly List<int[]?>         _dfaNext   = [];
    private readonly List<bool>           _dfaAccept = [];
    private readonly Dictionary<string, int> _dfaIndex = new(StringComparer.Ordinal);
    private readonly Lock                 _lock = new();

    public int NewState()
    {
        _edges.Add([]);
        _epsilon.Add([]);
        return _edges.Count - 1;
    }

    public int StartState { get; private set; } = -1;

    public void AddEdge(int from, byte low, byte high, int to) => _edges[from].Add((low, high, to));

    public void AddEpsilon(int from, int to) => _epsilon[from].Add(to);

    public void MarkAccept(int state) => _accept.Add(state);

    /// <summary>Fixes the start state; the DFA's initial state is then <see cref="Initial"/>.</summary>
    public void Seal(int start)
    {
        StartState = start;
        Initial    = DfaState(Closure([start]));
    }

    public int Initial { get; private set; } = Dead;

    public int NfaStates => _edges.Count;

    public bool IsAccepting(int dfa) => dfa >= 0 && _dfaAccept[dfa];

    /// <summary>The DFA state after reading <paramref name="value"/>, or <see cref="Dead"/>.</summary>
    public int Next(int dfa, byte value)
    {
        if (dfa < 0) return Dead;
        var row = _dfaNext[dfa];
        if (row is not null)
        {
            var cached = row[value];
            if (cached != -2) return cached;
        }

        lock (_lock)
        {
            row = _dfaNext[dfa] ??= Enumerable.Repeat(-2, 256).ToArray();
            if (row[value] != -2) return row[value];
            var targets = new List<int>();
            foreach (var state in _dfaStates[dfa])
            {
                foreach (var (low, high, to) in _edges[state])
                {
                    if (value >= low && value <= high) targets.Add(to);
                }
            }

            var next = targets.Count == 0 ? Dead : DfaState(Closure(targets));
            row[value] = next;
            return next;
        }
    }

    public int Next(int dfa, ReadOnlySpan<byte> bytes)
    {
        foreach (var b in bytes)
        {
            dfa = Next(dfa, b);
            if (dfa < 0) return Dead;
        }

        return dfa;
    }

    /// <summary>Whether the automaton accepts <paramref name="bytes"/> exactly.</summary>
    public bool Accepts(ReadOnlySpan<byte> bytes) => IsAccepting(Next(Initial, bytes));

    private int[] Closure(IEnumerable<int> states)
    {
        var seen  = new HashSet<int>();
        var stack = new Stack<int>(states);
        while (stack.Count > 0)
        {
            var state = stack.Pop();
            if (!seen.Add(state)) continue;
            foreach (var next in _epsilon[state]) stack.Push(next);
        }

        // Only states with outgoing byte edges or accepting matter for identity.
        var result = seen.Where(s => _edges[s].Count > 0 || _accept.Contains(s)).ToArray();
        Array.Sort(result);
        return result;
    }

    private int DfaState(int[] states)
    {
        var key = string.Join(',', states);
        if (_dfaIndex.TryGetValue(key, out var index)) return index;
        index = _dfaStates.Count;
        _dfaStates.Add(states);
        _dfaNext.Add(null);
        _dfaAccept.Add(states.Any(_accept.Contains));
        _dfaIndex[key] = index;
        return index;
    }
}

/// <summary>A piece of an NFA under construction: enter at <see cref="Start"/>, leave at <see cref="End"/>.</summary>
public readonly record struct Fragment(int Start, int End);

/// <summary>Thompson-construction combinators over a <see cref="ByteAutomaton"/>.</summary>
public sealed class AutomatonBuilder
{
    public AutomatonBuilder() => Automaton = new ByteAutomaton();

    public ByteAutomaton Automaton { get; }

    public ByteAutomaton Build(Fragment root)
    {
        Automaton.MarkAccept(root.End);
        Automaton.Seal(root.Start);
        return Automaton;
    }

    public Fragment Empty()
    {
        var s = Automaton.NewState();
        return new Fragment(s, s);
    }

    public Fragment Range(byte low, byte high)
    {
        var a = Automaton.NewState();
        var b = Automaton.NewState();
        Automaton.AddEdge(a, low, high, b);
        return new Fragment(a, b);
    }

    public Fragment Ranges(params (byte Low, byte High)[] ranges)
    {
        var a = Automaton.NewState();
        var b = Automaton.NewState();
        foreach (var (low, high) in ranges) Automaton.AddEdge(a, low, high, b);
        return new Fragment(a, b);
    }

    public Fragment Literal(ReadOnlySpan<byte> bytes)
    {
        var start = Automaton.NewState();
        var at    = start;
        foreach (var b in bytes)
        {
            var next = Automaton.NewState();
            Automaton.AddEdge(at, b, b, next);
            at = next;
        }

        return new Fragment(start, at);
    }

    public Fragment Literal(string text) => Literal(System.Text.Encoding.UTF8.GetBytes(text));

    public Fragment Sequence(params Fragment[] parts)
    {
        if (parts.Length == 0) return Empty();
        for (int i = 0; i + 1 < parts.Length; i++) Automaton.AddEpsilon(parts[i].End, parts[i + 1].Start);
        return new Fragment(parts[0].Start, parts[^1].End);
    }

    public Fragment Choice(params Fragment[] options)
    {
        var start = Automaton.NewState();
        var end   = Automaton.NewState();
        foreach (var option in options)
        {
            Automaton.AddEpsilon(start, option.Start);
            Automaton.AddEpsilon(option.End, end);
        }

        return new Fragment(start, end);
    }

    public Fragment Optional(Fragment inner)
    {
        Automaton.AddEpsilon(inner.Start, inner.End);
        return inner;
    }

    public Fragment Star(Fragment inner)
    {
        var start = Automaton.NewState();
        var end   = Automaton.NewState();
        Automaton.AddEpsilon(start, inner.Start);
        Automaton.AddEpsilon(start, end);
        Automaton.AddEpsilon(inner.End, inner.Start);
        Automaton.AddEpsilon(inner.End, end);
        return new Fragment(start, end);
    }

    public Fragment Plus(Func<Fragment> make) => Sequence(make(), Star(make()));

    /// <summary>Between <paramref name="min"/> and <paramref name="max"/> (null: unbounded) repetitions.</summary>
    public Fragment Repeat(Func<Fragment> make, int min, int? max)
    {
        var parts = new List<Fragment>();
        for (int i = 0; i < min; i++) parts.Add(make());
        if (max is null) parts.Add(Star(make()));
        else
        {
            for (int i = min; i < max; i++) parts.Add(Optional(make()));
        }

        return Sequence(parts.ToArray());
    }
}
