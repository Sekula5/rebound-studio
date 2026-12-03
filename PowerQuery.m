// Name the function ReboundTable and set Root to the exports directory.
(source as text, name as text) as table =>
let
    Root = "C:\ReboundStudio\exports",
    Base = Root & "\" & source & "\",
    Snapshot = Text.Trim(Text.FromBinary(File.Contents(Base & "latest.txt"), TextEncoding.Utf8)),
    Rows = Csv.Document(File.Contents(Base & Snapshot & "\" & name & ".csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Rows, [PromoteAllScalars=true]),
    NumericNames = {"mass_kg","box_cm","effective_drop_cm","jump_cm","contact_ms","rsi_m_s","dri","net_impulse_ns","mean_grf_n","mean_grf_bw","net_impulse_ns_kg","entry_m_s","takeoff_m_s","braking_net_impulse_ns","propulsive_net_impulse_ns","braking_ms","propulsion_ms","propulsive_grf_bw","P10","P25","P50","P75","P90"},
    NumberTypes = List.Transform(List.Intersect({Table.ColumnNames(Headers),NumericNames}), each {_, type number}),
    Typed = Table.TransformColumnTypes(Headers, NumberTypes & (if name="trials" then {{"test_date",type date},{"athlete_id",type text},{"trial_id",type text}} else {{"n_athletes",Int64.Type}}), "en-US")
in
    Typed
