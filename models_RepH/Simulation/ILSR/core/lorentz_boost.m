function [B, dB] = lorentz_boost(b)
% LORENTZ_BOOST  Boost as a closed-form Lorentz group element.
%   b : d x 1 unconstrained vector, rapidity r = ||b||, direction u = b / r
%   B = [ cosh r        sinhc(r) b'                       ]
%       [ sinhc(r) b    I + coshc(r) b b'                 ]
% with sinhc(r) = sinh(r)/r and coshc(r) = (cosh(r)-1)/r^2, limits 1 and 1/2
% at r = 0.  Using b (not eta*u) avoids the 0/0 division for the identity.
%   dB : (d+1) x (d+1) x d, derivative with respect to b(k) (optional).
b = b(:);
d = numel(b);
r = norm(b);

[sc, cc, sh, ch] = boost_scalars(r);

B = [ch,      (sc * b)';
     sc * b,  eye(d, 'like', b) + cc * (b * b')];

if nargout > 1
    dB = zeros(d+1, d+1, d, 'like', b);
    if r > 0
        u = b / r;
    else
        u = zeros(d, 1, 'like', b);
    end
    [dsc, dcc] = boost_scalar_derivs(r, sc, cc, sh, ch);
    for k = 1:d
        dk = zeros(d+1, d+1, 'like', b);
        dk(1, 1) = sh * u(k);
        for l = 1:d
            % time / space blocks: sinhc(r) * b_l
            dk(1, 1+l) = dsc * u(k) * b(l) + sc * (l == k);
            dk(1+l, 1) = dk(1, 1+l);
        end
        for j = 1:d
            for l = 1:d
                % spatial block: delta_jl + coshc(r) * b_j * b_l
                dk(1+j, 1+l) = dcc * u(k) * b(j) * b(l) ...
                    + cc * ((j == k) * b(l) + b(j) * (l == k));
            end
        end
        dB(:, :, k) = dk;
    end
end
end

% -------------------------------------------------------------------------
function [sc, cc, sh, ch] = boost_scalars(r)
if r < 1e-4
    r2 = r * r;
    sc = 1 + r2/6 + r2*r2/120;
    cc = 0.5 + r2/24 + r2*r2/720;
else
    sc = sinh(r) / r;
    cc = 2 * (sinh(r/2) / r)^2;
end
sh = sinh(r);
ch = cosh(r);
end

function [dsc, dcc] = boost_scalar_derivs(r, sc, cc, sh, ch)
if r < 1e-4
    dsc = r/3 + r^3/30;
    dcc = r/12 + r^3/180;
else
    dsc = (ch - sc) / r;
    dcc = (sh - 2*r*cc) / r^2;
end
end
