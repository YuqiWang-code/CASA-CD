function grads = lc_direct_backward(X, dir, dY)
% LC_DIRECT_BACKWARD  Gradients w.r.t. effective coefficients u and b.
kt = dir.u + dir.b;
ks = dir.u - dir.b;
[~, S] = lc_forward_folded(X, kt, ks);
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2,1);
r = sqrt(q);
dotY = sum(dY .* S, 1);
JS = S; JS(2:end,:,:) = -JS(2:end,:,:);
gS = dY ./ r - dotY .* JS ./ (r.^3);
% perturb each coefficient directly through kt/ks
gu = zeros(3,3); gb = zeros(3,3);
for dy = -1:1
    for dx = -1:1
        N = replicate_shift(X,dy,dx);
        % T += dkt*t, Z += dks*z
        gt = sum(gS(1,:,:) .* N(1,:,:), 'all');
        gz = sum(gS(2:end,:,:) .* N(2:end,:,:), 'all');
        gu(dy+2,dx+2) = gt + gz;   % d(kt+ks)/du = 2? no: kt=u+b, ks=u-b -> d/du = gt+gz
        gb(dy+2,dx+2) = gt - gz;   % d/du? kt: +1, ks: -1 -> gt - gz
    end
end
gu = gu; gb = gb;
grads.u = gu; grads.b = gb;
end
