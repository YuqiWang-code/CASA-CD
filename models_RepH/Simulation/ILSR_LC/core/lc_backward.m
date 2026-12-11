function grads = lc_backward(X, prm, dY)
% LC_BACKWARD  Backward pass for the four-branch operator (FP64 reference).
%   X   : (d+1) x H x W input points
%   prm : raw parameters (theta_c, theta_h, theta_v, theta_i)
%   dY  : upstream Euclidean gradient w.r.t. the fused output Y
% Returns grads.theta_c / theta_h / theta_v / theta_i (softplus chain applied).
co = lc_coefficients(prm);
SC = zeros(size(X),'like',X);
for dy = -1:1
    for dx = -1:1
        SC = SC + co.c(dy+2,dx+2) .* replicate_shift(X,dy,dx);
    end
end
SH = zeros(size(X),'like',X);
for s = [-1,1]
    SH = SH + co.h((s+1)/2+1) .* (X + geodesic_reflect(replicate_shift(X,0,s)));
end
SV = zeros(size(X),'like',X);
for s = [-1,1]
    SV = SV + co.v((s+1)/2+1) .* (X + geodesic_reflect(replicate_shift(X,s,0)));
end
SI = co.i .* X;
S = SC + SH + SV + SI;
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2,1);
r = sqrt(q);
dotY = sum(dY .* S, 1);
JS = S; JS(2:end,:,:) = -JS(2:end,:,:);
gS = dY ./ r - dotY .* JS ./ (r.^3);
dcd = zeros(3,3);
for dy = -1:1
    for dx = -1:1
        N = replicate_shift(X,dy,dx);
        dcd(dy+2,dx+2) = sum(gS(:) .* N(:));
    end
end
dh = zeros(1,2); dv = zeros(1,2);
for s = [-1,1]
    idx = (s+1)/2+1;
    tmpH = X + geodesic_reflect(replicate_shift(X,0,s));
    tmpV = X + geodesic_reflect(replicate_shift(X,s,0));
    dh(idx) = sum(gS(:) .* tmpH(:));
    dv(idx) = sum(gS(:) .* tmpV(:));
end
di = sum(gS(:) .* X(:));
sig = @(x) 1./(1+exp(-x));
grads.theta_c = dcd .* sig(prm.theta_c);
grads.theta_h = dh .* sig(prm.theta_h);
grads.theta_v = dv .* sig(prm.theta_v);
grads.theta_i = di .* sig(prm.theta_i);
end
