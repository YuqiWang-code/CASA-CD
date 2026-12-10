function s = num_str(x, fmt)
% NUM_STR  Format one number for CSV output ('nan' / 'inf' kept distinguishable).
if nargin < 2
    fmt = '%.16g';
end
if isempty(x)
    s = 'nan';
elseif islogical(x)
    s = sprintf('%d', x);
elseif ischar(x)
    s = x;
elseif isnan(x)
    s = 'nan';
elseif isinf(x)
    if x > 0; s = 'inf'; else; s = '-inf'; end
elseif ~isreal(x)
    s = sprintf('%s%+si', num_str(real(x), fmt), num_str(imag(x), fmt));
elseif ~isfinite(x)
    s = 'nan';
else
    s = sprintf(fmt, x);
end
end
