function [S, Xi] = ilsr_expand(X, Ls, w)
% ILSR_EXPAND  Training-mode forward: branch transforms, positive-weight sum.
%   X  : (m x N) Lorentz points
%   Ls : cell of branch matrices
%   w  : non-negative weights summing to 1
%   S  : (m x N) inside the future cone, not yet normalized
%   Xi : branch outputs (only when requested)
K = numel(Ls);
S = zeros(size(X), 'like', X);
if nargout > 1
    Xi = cell(1, K);
end
for i = 1:K
    Yi = Ls{i} * X;
    S = S + w(i) * Yi;
    if nargout > 1
        Xi{i} = Yi;
    end
end
end
