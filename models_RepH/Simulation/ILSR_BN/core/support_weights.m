function [a, info] = support_weights(kind, guide, N, epsw)
% SUPPORT_WEIGHTS  Fixed training-time supports for the branch statistics.
%   kind  : 'full' | 'high' | 'low' | 'alt'
%   guide : 1 x N (or N x 1) in [0,1]; ignored for 'full' and 'alt'
%   epsw  : floor added before normalisation (default 1e-3)
%   'alt' is a fixed, task-agnostic complementary partition driven only by
%   the sample index; it is the generic-task fallback of the design note.
if nargin < 4 || isempty(epsw); epsw = 1e-3; end
if nargin < 3; N = numel(guide); end
switch kind
    case 'full'
        a = ones(N, 1);
    case 'high'
        a = guide(:) + epsw;
    case 'low'
        a = 1 - guide(:) + epsw;
    case 'alt'
        idx = (1:N).';
        a = double(mod(idx, 2) == 0) * 0.5 + 0.5 + epsw;
    otherwise
        error('ilsrbn:support', 'Unknown support kind "%s".', kind);
end
a = a / sum(a);
info.ess = sum(a) ^ 2 / sum(a .^ 2);
info.minw = min(a);
end
