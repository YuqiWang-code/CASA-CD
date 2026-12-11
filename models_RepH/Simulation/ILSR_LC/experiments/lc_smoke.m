%% lc_smoke.m -- minimal FP64/FP32 fold check and legality assertions (doc §14).
clear; clc; rng(2333);
HERE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(HERE,'..')));
d = 8; H = 16; W = 16;
z = randn(d,H,W) * 0.2;
X = lorentz_lift(z);
c = 0.025 * ones(3,3); c(2,2) = 0.30;
b = zeros(3,3); b(2,[1,3]) = 0.025; b([1,3],2) = 0.025;
co = struct('c',c,'h',[b(2,1) b(2,3)],'v',[b(1,2) b(3,2)],'i',0.30);
[Ye,Yr,br,ms,Sl] = lc_forward_expanded(X,co);
[kt,ks] = lc_fold(co);
Yf = lc_forward_folded(X,kt,ks);
err = max(abs(Ye(:)-Yf(:)));
rel = err / max(max(abs(Yf(:))),eps);
err_raw = max(abs(Yr(:)-Yf(:)));
qY = Yf(1,:,:).^2 - sum(Yf(2:end,:,:).^2,1);
fprintf('FP64 fold abs=%.4e rel=%.4e raw=%.4e\n',err,rel,err_raw);
fprintf('manifold residual=%.4e min time=%.4e\n', max(abs(qY(:)-1)), min(reshape(Yf(1,:,:),[],1)));
assert(err <= 1e-12 && rel <= 1e-12 && err_raw <= 1e-12);
assert(all(Yf(1,:,:) > 0, 'all'));
assert(max(abs(qY(:)-1)) <= 1e-12);
% constant-field control: contrast branches (not the full output) must be O
Xc = repmat(X(:,1,1), [1,H,W]);
[~,~,bc,~,~] = lc_forward_expanded(Xc,co);
O = zeros(size(Xc),'like',Xc); O(1,:,:) = 1;
assert(max(abs(bc{2}(:)-O(:))) <= 1e-12);
assert(max(abs(bc{3}(:)-O(:))) <= 1e-12);
% native FP32 (not FP64 accumulation)
Xs = single(X); cos_ = struct('c',single(c),'h',single(co.h),'v',single(co.v),'i',single(co.i));
Yes = lc_forward_expanded(Xs,cos_);
[kts,kss] = lc_fold(cos_);
Yfs = lc_forward_folded(Xs,kts,kss);
fprintf('FP32 native fold abs=%.4e\n', double(max(abs(Yes(:)-Yfs(:)))));
assert(double(max(abs(Yes(:)-Yfs(:)))) <= 2e-4);
% negative control: discard the branch masses
Sn = zeros(size(X),'like',X);
for j = 1:4, Sn = Sn + br{j}; end
Yn = lorentz_normalize_checked(Sn);
fprintf('discarding mass: difference=%.4e\n', max(abs(Yn(:)-Yf(:))));
% gradient check (central differences on raw softplus parameters)
prm = struct('theta_c',inv_softplus(c),'theta_h',inv_softplus(co.h), ...
             'theta_v',inv_softplus(co.v),'theta_i',inv_softplus(co.i));
rng(7); Zt = randn(d,H,W)*0.1; %#ok<NASGU>
Yp = lc_forward_expanded(X,co); %#ok<NASGU>
% directional finite-difference on the scalar loss L = sum(w .* Y)
w = randn(size(X));
Lfun = @(p) lc_loss_wrapper(X, p, w);
g = lc_backward(X, prm, w);
% perturb theta_i and one theta_c entry
hstep = 1e-6;
L0 = Lfun(prm);
for f = {'theta_i','theta_c','theta_h','theta_v'}
    fn = f{1};
    switch fn
        case 'theta_i', mask = true(size(prm.(fn)));
        otherwise, mask = false(size(prm.(fn))); mask(1) = true;
    end
    if strcmp(fn,'theta_c'), mask(2,2) = true; end
    p1 = prm; p2 = prm;
    p1.(fn)(mask) = p1.(fn)(mask) + hstep;
    p2.(fn)(mask) = p2.(fn)(mask) - hstep;
    fd = (Lfun(p1) - Lfun(p2)) / (2*hstep);
    an = sum(g.(fn)(mask));
    fprintf('grad %-9s fd=%+.6e an=%+.6e rel=%.2e\n', fn, fd, an, abs(fd-an)/max(1,abs(fd)));
end
fprintf('LC smoke OK\n');

function L = lc_loss_wrapper(X, prm, w)
co = lc_coefficients(prm);
Y = lc_forward_expanded(X, co);
L = sum(w(:) .* Y(:));
end
