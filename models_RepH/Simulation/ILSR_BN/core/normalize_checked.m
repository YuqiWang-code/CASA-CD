function [Y, q] = normalize_checked(S, opts)
% NORMALIZE_CHECKED  Y = S / sqrt(q(S)) with q(S) = -S'*J*S = t^2 - ||z||^2.
%   Only future timelike vectors are accepted.  Invalid points raise an error
%   (default) or are reported through the second output when opts.mode='report'.
%   Accumulation of q is done in double even for single inputs: precision lost
%   in single coordinates cannot be recovered afterwards, but the stopping
%   criterion should not add avoidable error.
if nargin < 2 || isempty(opts); opts = struct(); end
mode = 'error';
if isfield(opts, 'mode'); mode = opts.mode; end
m = size(S, 1);
Sd = double(S);
q = Sd(1, :) .^ 2 - sum(Sd(2:end, :) .^ 2, 1);
bad = ~isfinite(q) | q <= 0 | Sd(1, :) <= 0 | any(~isfinite(Sd), 1);
if any(bad) && strcmp(mode, 'error')
    error('ilsrbn:InvalidCone', '%d of %d vectors are not future timelike (min q = %g, min t = %g).', ...
        sum(bad), numel(bad), min(q), min(Sd(1, :)));
end
sq = sqrt(max(q, realmin));
Y = cast(Sd ./ sq, 'like', S);
if m ~= size(Y, 1)
    error('ilsrbn:shape', 'Unexpected shape.');
end
end
