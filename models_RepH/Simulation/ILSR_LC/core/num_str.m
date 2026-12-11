function s = num_str(x)
% NUM_STR  Lossless-ish decimal string for CSV cells (inf/nan spelled out).
if ischar(x) || isstring(x)
    s = char(x);
elseif ~isfinite(x)
    if isnan(x), s = 'nan'; elseif x > 0, s = 'inf'; else, s = '-inf'; end
elseif x == round(x) && abs(x) < 1e15
    s = sprintf('%.0f', x);
else
    s = sprintf('%.17g', x);
end
s = strrep(s, ',', ';');
end
