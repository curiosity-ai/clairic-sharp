namespace Clairic.Head;

/// <summary>Constants of the typed readout (clairic_runtime/model.py).</summary>
public static class HeadConstants
{
    public const int    MaxSpan          = 64;
    public const int    TrimClasses      = 8;
    public const int    Bins             = 256;
    public const int    NumberDigits     = 12;
    public const int    MinExponent      = -12;
    public const int    MaxExponent      = 15;
    public const int    ExponentClasses  = MaxExponent - MinExponent + 2;
    public const int    YearDigits       = 4;
    public const int    YearLow          = 1800;
    public const int    YearHigh         = 2199;
    public const int    YearOutside      = YearHigh - YearLow + 1;
    public const int    YearClasses      = YearOutside + 1;
    public const int    ListSlots        = 32;
    public const int    LexicalDigits    = 4;
    public const float  EstimateSpreadLimit = 2f;
    public const int    NumberWidth      = 2 + ExponentClasses + NumberDigits * 10;
    public const int    GroupDigits      = 3;
    public const int    GroupClasses     = 1000;
    public const int    GroupLow         = -4;  // MIN_EXPONENT // 3 (floor)
    public const int    GroupHigh        = 5;   // MAX_EXPONENT // 3
    public const int    NumberGroups     = GroupHigh - GroupLow + 1;
    public const int    DigitSlots       = NumberDigits + YearDigits + 2 + 2 + 2 + 2;
    public const int    YearSlot         = NumberDigits;
    public const int    DaySlot          = NumberDigits + YearDigits;
    public const int    HourSlot         = NumberDigits + YearDigits + 2;
    public const int    MinuteSlot       = NumberDigits + YearDigits + 4;
    public const int    SecondSlot       = NumberDigits + YearDigits + 6;
    public const int    DateWidth        = YearDigits * 10 + YearClasses + 12 + 31;
    public const int    TimeWidth        = 24 + 60 + 60;
    public const float  Masked           = -1e9f;
    public const double CopyConfident    = 0.9;
    public const double CopyMinConfidence = 0.5;
    public const int    Below            = 1;
    public const int    Above            = 2;
    public const int    EdgeNegative     = 0;
    public const int    EdgeZero         = 1;
    public const int    EdgePositive     = 2;

    /// <summary>ROUTE_KINDS: the kind embedding of a field query; list items follow at 8 (number_list) and 9 (date_list).</summary>
    public static readonly string[] RouteKinds = ["text", "tags", "number", "date", "time", "estimate", "number_list", "date_list"];

    /// <summary>FIELD_KINDS: the head kinds a field can have.</summary>
    public static readonly string[] FieldKinds = ["text", "number", "date", "time", "datetime", "estimate", "text_list", "number_list", "date_list"];

    public static readonly string[] ListKinds = ["number_list", "date_list"];
}
