function H = core_local()
% CORE_LOCAL  Helpers for the ILSR-LC v2 numerical verification.
%
%   H = core_local() returns a struct of function handles:
%     lift_points, lorentz_distance, lorentz_normalize_checked, lorentz_rho,
%     B_mu_apply, B_mu_inv_apply, B_mu_matrix, reflection_apply,
%     conv3x3_replicate, lc_fold, lc_operator_folded, lc_operator_expanded,
%     check_kernel_cones, write_csv, num_str, softplus
%
%   Lorentz model: x = (t,z), t = sqrt(1+||z||^2), J = diag(1,-1,...,-1).
%   Arrays are (d+1) x N for point sets and (d+1) x H x W for images.
%   The file is ASCII-only by design (MATLAB R2022a, Windows console).

H = struct();
H.lift_points              = @lift_points;
H.lorentz_distance         = @lorentz_distance;
H.lorentz_normalize_checked = @lorentz_normalize_checked;
H.lorentz_rho              = @lorentz_rho;
H.B_mu_apply               = @B_mu_apply;
H.B_mu_inv_apply           = @B_mu_inv_apply;
H.B_mu_matrix              = @B_mu_matrix;
H.reflection_apply         = @reflection_apply;
H.conv3x3_replicate        = @conv3x3_replicate;
H.lc_fold                  = @lc_fold;
H.lc_operator_folded       = @lc_operator_folded;
H.lc_operator_expanded     = @lc_operator_expanded;
H.check_kernel_cones       = @check_kernel_cones;
H.write_csv                = @write_csv;
H.num_str                  = @num_str;
H.softplus                 = @softplus;
end

% ---------------------------------------------------------------------------
function X = lift_points(z)
% LIFT_POINTS  X = (sqrt(1+||z||^2); z), works for (d x N) and (d x H x W).
n2 = sum(z.^2, 1);
X = cat(1, sqrt(1 + n2), z);
end

% ---------------------------------------------------------------------------
function [Y, q, margin, rho] = lorentz_normalize_checked(S)
% LORENTZ_NORMALIZE_CHECKED  Y = S / sqrt(q(S)); no silent repair.
%   Returns q(S), the cone margin q/t^2, and rho = atanh(||z||/t) of S.
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2, 1);
if any(~isfinite(S(:)))
    error('LCv2:NonFinite', 'Non-finite entries in S.');
end
if any(~isfinite(q(:)))
    error('LCv2:NonFiniteQ', 'Non-finite q(S).');
end
if any(q(:) <= 0)
    error('LCv2:IllegalCone', 'q(S) <= 0: S is not future timelike (min q = %.3e).', min(q(:)));
end
t = S(1,:,:);
nz = sqrt(sum(S(2:end,:,:).^2, 1));
margin = q ./ (t.^2);
ratio = nz ./ t;
ratio = min(ratio, 1 - eps(class(ratio)));
rho = atanh(ratio);
Y = S ./ sqrt(q);
end

% ---------------------------------------------------------------------------
function rho = lorentz_rho(S)
% LORENTZ_RHO  rho = atanh(||z||/t) for future timelike S (no normalization).
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2, 1);
if any(q(:) <= 0)
    error('LCv2:IllegalCone', 'q(S) <= 0 in lorentz_rho.');
end
t = S(1,:,:);
nz = sqrt(sum(S(2:end,:,:).^2, 1));
ratio = min(nz ./ t, 1 - eps(class(t)));
rho = atanh(ratio);
end

% ---------------------------------------------------------------------------
function D = lorentz_distance(X, Y)
% LORENTZ_DISTANCE  d(x,y) = acosh(<x,y>_J / sqrt(q(x) q(y))).
%   Uses the stable equivalent 2*asinh(sqrt((u-1)/2)).
qx = X(1,:).^2 - sum(X(2:end,:).^2, 1);
qy = Y(1,:).^2 - sum(Y(2:end,:).^2, 1);
if any(qx(:) <= 0) || any(qy(:) <= 0)
    error('LCv2:IllegalCone', 'Non-positive q in lorentz_distance.');
end
u = (X(1,:).*Y(1,:) - sum(X(2:end,:).*Y(2:end,:), 1)) ./ sqrt(qx.*qy);
u = max(u, 1);
D = 2 * asinh(sqrt(max(u - 1, 0) / 2));
end

% ---------------------------------------------------------------------------
function W = B_mu_apply(mu, V)
% B_MU_APPLY  Local reference transform B_mu (Lorentz boost), applied to V.
%   mu : (d+1) x N, future timelike base points.
%   V  : (d+1) x N.
%   t' = tm*t - zm'*Vz ; z' = Vz + zm*((zm'*Vz)/(1+tm) - t)
tm = mu(1,:);
zm = mu(2:end,:);
Vt = V(1,:);
Vz = V(2:end,:);
zd = sum(zm .* Vz, 1);
W = cat(1, tm.*Vt - zd, Vz + zm .* (zd./(1 + tm) - Vt));
end

% ---------------------------------------------------------------------------
function W = B_mu_inv_apply(mu, V)
% B_MU_INV_APPLY  Inverse local reference transform.
%   t' = tm*t + zm'*Vz ; z' = Vz + zm*((zm'*Vz)/(1+tm) + t)
tm = mu(1,:);
zm = mu(2:end,:);
Vt = V(1,:);
Vz = V(2:end,:);
zd = sum(zm .* Vz, 1);
W = cat(1, tm.*Vt + zd, Vz + zm .* (zd./(1 + tm) + Vt));
end

% ---------------------------------------------------------------------------
function B = B_mu_matrix(mu)
% B_MU_MATRIX  Dense (d+1) x (d+1) matrix of B_mu.
d = numel(mu) - 1;
I = eye(d + 1, class(mu));
B = B_mu_apply(mu, I);
end

% ---------------------------------------------------------------------------
function W = reflection_apply(V)
% REFLECTION_APPLY  R = diag(1,-1,...,-1) on the channel dimension.
d = size(V,1) - 1;
W = V .* [1; -ones(d,1)];
end

% ---------------------------------------------------------------------------
function Y = replicate_shift(X, dy, dx)
% REPLICATE_SHIFT  Shift an image (d+1) x H x W with replicate padding.
Hh = size(X,2);
Ww = size(X,3);
iy = max(1, min(Hh, (1:Hh) + dy));
ix = max(1, min(Ww, (1:Ww) + dx));
Y = X(:, iy, ix);
end

% ---------------------------------------------------------------------------
function Y = zero_shift(X, dy, dx)
% ZERO_SHIFT  Shift an image (d+1) x H x W with zero padding.
Hh = size(X,2);
Ww = size(X,3);
Y = zeros(size(X), 'like', X);
ys = (1:Hh) + dy;
xs = (1:Ww) + dx;
gy = find(ys >= 1 & ys <= Hh);
gx = find(xs >= 1 & xs <= Ww);
Y(:, ys(gy), xs(gx)) = X(:, gy, gx);
end

% ---------------------------------------------------------------------------
function Y = conv3x3_replicate(X, k, pad)
% CONV3X3_REPLICATE  One scalar kernel k applied to all channels of X.
if nargin < 3
    pad = 'replicate';
end
Y = zeros(size(X), 'like', X);
for dy = -1:1
    for dx = -1:1
        w = k(dy + 2, dx + 2);
        if w == 0
            continue;
        end
        if strcmpi(pad, 'replicate')
            N = replicate_shift(X, dy, dx);
        else
            N = zero_shift(X, dy, dx);
        end
        Y = Y + w .* N;
    end
end
end

% ---------------------------------------------------------------------------
function check_kernel_cones(a, b)
% CHECK_KERNEL_CONES  Legal folded kernel requires kt = a+b >= |ks| = |a-b|.
kt = a + b;
ks = a - b;
if any(kt(:) < abs(ks(:)) - 1e-12)
    error('LCv2:IllegalKernel', ...
        'kt < |ks|: folded kernel is not cone preserving (max violation %.3e).', ...
        max(kt(:) - abs(ks(:))));
end
if ~any(kt(:) > 0)
    error('LCv2:ZeroTime', 'All time-kernel coefficients are non-positive.');
end
end

% ---------------------------------------------------------------------------
function [a, b, kt, ks] = lc_fold(c, h, v, i)
% LC_FOLD  Map branch coefficients (c,h,v,i) to folded kernels (a,b).
%   a = c with a(2,2) += i + sum(h) + sum(v)
%   b(2,1)=h(1), b(2,3)=h(2), b(1,2)=v(1), b(3,2)=v(2), else 0.
if any([c(:); h(:); v(:); i(:)] < 0)
    error('LCv2:NegativeCoeff', 'Branch coefficients must be non-negative.');
end
a = c;
a(2,2) = a(2,2) + i + sum(h(:)) + sum(v(:));
b = zeros(3, 3, 'like', c);
b(2,1) = h(1);
b(2,3) = h(2);
b(1,2) = v(1);
b(3,2) = v(2);
kt = a + b;
ks = a - b;
check_kernel_cones(a, b);
end

% ---------------------------------------------------------------------------
function [Y, S, info] = lc_operator_folded(X, a, b, opts)
% LC_OPERATOR_FOLDED  Folded structured Lorentz 3x3 operator.
%   frame = 'global' : Y = N(conv(X,a) + R*conv(X,b))
%   frame = 'local'  : A,B as above; mu = X at each pixel;
%                      S = B_mu(A) + R*B_mu(B); Y_local = N(S);
%                      Y = B_mu^{-1}(Y_local).
if nargin < 4
    opts = struct();
end
frame = get_opt(opts, 'frame', 'global');
pad = get_opt(opts, 'padding', 'replicate');
check_kernel_cones(a, b);
A = conv3x3_replicate(X, a, pad);
Bk = conv3x3_replicate(X, b, pad);
sz = size(X);
d1 = sz(1);
Sg = A + reflection_apply(Bk);
info = struct('A', A, 'Bk', Bk, 'frame', frame, 'padding', pad);
if strcmpi(frame, 'global')
    [Y, q, margin, rho] = lorentz_normalize_checked(Sg);
    S = Sg;
    info.q = q;
    info.margin = margin;
    info.rho = rho;
else
    mu = reshape(X, d1, []);
    Af = reshape(A, d1, []);
    Bkf = reshape(Bk, d1, []);
    Sf = B_mu_apply(mu, Af) + reflection_apply(B_mu_apply(mu, Bkf));
    S = reshape(Sf, sz);
    [Yl, q, margin, rho] = lorentz_normalize_checked(S);
    Yg = B_mu_inv_apply(mu, reshape(Yl, d1, []));
    Y = reshape(Yg, sz);
    info.S_local = S;
    info.Y_local = reshape(Yl, sz);
    info.q = q;
    info.margin = margin;
    info.rho = rho;
end
end

% ---------------------------------------------------------------------------
function [Y, S, info] = lc_operator_expanded(X, c, h, v, i, opts)
% LC_OPERATOR_EXPANDED  Four-branch operator in raw-sum form.
%   S_C = sum_delta c_delta X_delta
%   S_H = sum_s h_s (X0 + R X_s)   (horizontal)
%   S_V = sum_s v_s (X0 + R X_s)   (vertical)
%   S_I = i X0
%   frame = 'local' uses U_delta = B_mu(X_delta) with mu = X(p).
%   branchNorm = true fuses normalized branches with mass weights
%   (mathematically equal to the raw sum, used only as a check).
if nargin < 6
    opts = struct();
end
frame = get_opt(opts, 'frame', 'global');
pad = get_opt(opts, 'padding', 'replicate');
branchNorm = get_opt(opts, 'branchNorm', false);
isLocal = strcmpi(frame, 'local');
sz = size(X);
d1 = sz(1);
mu = reshape(X, d1, []);
if isLocal
    X0 = reshape(B_mu_apply(mu, mu), sz);   % equals the origin
else
    X0 = X;
end
SC = zeros(sz, 'like', X);
for dy = -1:1
    for dx = -1:1
        w = c(dy + 2, dx + 2);
        if w == 0
            continue;
        end
        if strcmpi(pad, 'replicate')
            Xs = replicate_shift(X, dy, dx);
        else
            Xs = zero_shift(X, dy, dx);
        end
        if isLocal
            Xs = reshape(B_mu_apply(mu, reshape(Xs, d1, [])), sz);
        end
        SC = SC + w .* Xs;
    end
end
SH = zeros(sz, 'like', X);
for s = [-1, 1]
    w = h((s + 1)/2 + 1);
    if w == 0
        continue;
    end
    if strcmpi(pad, 'replicate')
        Xs = replicate_shift(X, 0, s);
    else
        Xs = zero_shift(X, 0, s);
    end
    if isLocal
        Xs = reshape(B_mu_apply(mu, reshape(Xs, d1, [])), sz);
    end
    SH = SH + w .* (X0 + reflection_apply(Xs));
end
SV = zeros(sz, 'like', X);
for s = [-1, 1]
    w = v((s + 1)/2 + 1);
    if w == 0
        continue;
    end
    if strcmpi(pad, 'replicate')
        Xs = replicate_shift(X, s, 0);
    else
        Xs = zero_shift(X, s, 0);
    end
    if isLocal
        Xs = reshape(B_mu_apply(mu, reshape(Xs, d1, [])), sz);
    end
    SV = SV + w .* (X0 + reflection_apply(Xs));
end
SI = i .* X0;
Slist = {SC, SH, SV, SI};
info = struct('frame', frame, 'padding', pad, 'branchNorm', branchNorm);
info.Slist = Slist;
if branchNorm
    Sfused = zeros(sz, 'like', X);
    branches = cell(1, 4);
    masses = cell(1, 4);
    for j = 1:4
        Sb = Slist{j};
        if all(Sb(:) == 0)
            branches{j} = [];
            masses{j} = [];
            continue;
        end
        [Yb, qb] = lorentz_normalize_checked(Sb);
        branches{j} = Yb;
        masses{j} = sqrt(qb);
        Sfused = Sfused + masses{j} .* Yb;
    end
    S = Sfused;
    info.branches = branches;
    info.masses = masses;
else
    S = SC + SH + SV + SI;
end
if isLocal
    [Yl, q, margin, rho] = lorentz_normalize_checked(S);
    Yg = B_mu_inv_apply(mu, reshape(Yl, d1, []));
    Y = reshape(Yg, sz);
    info.S_local = S;
    info.Y_local = reshape(Yl, sz);
    info.q = q;
    info.margin = margin;
    info.rho = rho;
else
    [Y, q, margin, rho] = lorentz_normalize_checked(S);
    info.q = q;
    info.margin = margin;
    info.rho = rho;
end
end

% ---------------------------------------------------------------------------
function s = softplus(x)
% SOFTPLUS  Numerically stable log(1+exp(x)).
s = max(x, 0) + log1p(exp(-abs(x)));
end

% ---------------------------------------------------------------------------
function write_csv(path, header, rows)
% WRITE_CSV  Write a cell-of-cells CSV as UTF-8.
fid = fopen(path, 'w', 'n', 'UTF-8');
if fid < 0
    error('LCv2:IO', 'Cannot open %s for writing.', path);
end
fprintf(fid, '%s\n', strjoin(header, ','));
for k = 1:size(rows, 1)
    cells = cellfun(@num_str, rows(k, :), 'UniformOutput', false);
    fprintf(fid, '%s\n', strjoin(cells, ','));
end
fclose(fid);
end

% ---------------------------------------------------------------------------
function s = num_str(x)
% NUM_STR  Decimal string for CSV cells.
if ischar(x)
    s = x;
elseif isstring(x)
    s = char(x);
elseif islogical(x)
    s = sprintf('%d', x);
elseif ~isfinite(x)
    if isnan(x)
        s = 'nan';
    elseif x > 0
        s = 'inf';
    else
        s = '-inf';
    end
elseif x == round(x) && abs(x) < 1e15
    s = sprintf('%.0f', x);
else
    s = sprintf('%.17g', x);
end
s = strrep(s, ',', ';');
end

% ---------------------------------------------------------------------------
function v = get_opt(opts, name, default)
if isfield(opts, name)
    v = opts.(name);
else
    v = default;
end
end
