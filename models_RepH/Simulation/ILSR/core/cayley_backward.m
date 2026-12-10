function g = cayley_backward(C, GU)
% CAYLEY_BACKWARD  Analytic gradient of a Cayley rotation.
%   With C = (I-A)^{-1} and U = C(I+A) = 2C - I we have dU = 2 C dA C.
%   For raw(i,j) (i<j): dA = E_ij - E_ji, hence
%       dL/draw(i,j) = 2 * ( M(j,i) - M(i,j) ),  M = C * GU' * C,
%   where GU = dL/dU.  (The transposes matter: <GU, C E C> = tr(C GU' C E).)
d = size(C, 1);
M = C * GU' * C;
g = zeros(d*(d-1)/2, 1, 'like', GU);
k = 0;
for i = 1:d-1
    for j = i+1:d
        k = k + 1;
        g(k) = 2 * (M(j, i) - M(i, j));
    end
end
end
