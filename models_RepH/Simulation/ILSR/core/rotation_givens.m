function U = rotation_givens(theta, pairs)
% ROTATION_GIVENS  Product of Givens plane rotations.
%   theta : angles, one per pair
%   pairs : (K x 2) index pairs (default: all i<j in column order)
%   U     : product of the plane rotations, orthogonal with det = +1
if nargin < 2 || isempty(pairs)
    d = (1 + sqrt(1 + 8*numel(theta))) / 2;
    d = round(d);
    pairs = zeros(d*(d-1)/2, 2);
    k = 0;
    for i = 1:d-1
        for j = i+1:d
            k = k + 1;
            pairs(k, :) = [i, j];
        end
    end
end
d = max(pairs(:));
U = eye(d, 'like', theta);
for k = 1:size(pairs, 1)
    i = pairs(k, 1);
    j = pairs(k, 2);
    c = cos(theta(k));
    s = sin(theta(k));
    G = eye(d, 'like', theta);
    G(i, i) =  c;  G(i, j) = -s;
    G(j, i) =  s;  G(j, j) =  c;
    U = G * U;
end
end
