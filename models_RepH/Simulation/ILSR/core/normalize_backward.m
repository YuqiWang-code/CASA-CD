function gS = normalize_backward(S, gY)
% NORMALIZE_BACKWARD  Backprop through Y = S / sqrt(-<S,S>_L).
%   r = sqrt(-S'JS),  Y = S/r,  dY/dS = I/r + S S'J / r^3
% hence  gS = gY/r + J S (S' gY) / r^3.
% S and gY are (m x N); each column is handled independently.
m  = size(S, 1);
J  = lorentz_J(m);
nz = sqrt(sum(S(2:end, :).^2, 1));
q  = (S(1, :) - nz) .* (S(1, :) + nz);
r  = sqrt(q);
st = sum(S .* gY, 1);
gS = gY ./ r + (J * S) .* (st ./ r.^3);
end
