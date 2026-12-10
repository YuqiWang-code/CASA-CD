function [U, C] = rotation_cayley(raw)
% ROTATION_CAYLEY  Spatial rotation from a Cayley transform.
%   raw : vector of length d(d-1)/2, entries of the strictly upper triangle
%   A   : skew-symmetric matrix built from raw,  U = (I-A)^{-1}(I+A)
% U is orthogonal with det(U) = +1.  Cayley does not cover rotations having
% eigenvalue -1 (a representation limit, not a legality limit).  A linear
% solve is used instead of an explicit inverse.  C = (I-A)^{-1} is returned
% for the analytic backward pass (note U = 2C - I).
d = numel(raw);
dd = (1 + sqrt(1 + 8*d)) / 2;      % solve dd(dd-1)/2 = d
if abs(dd - round(dd)) > 1e-9
    error('rotation_cayley:badLength', ...
        'raw must have length d(d-1)/2, got %d.', d);
end
dd = round(dd);

A = zeros(dd, 'like', raw);
k = 0;
for i = 1:dd-1
    for j = i+1:dd
        k = k + 1;
        A(i, j) =  raw(k);
        A(j, i) = -raw(k);
    end
end

I = eye(dd, 'like', raw);
C = (I - A) \ I;
U = (I - A) \ (I + A);
end
