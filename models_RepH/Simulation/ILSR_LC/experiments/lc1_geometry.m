%% lc1_geometry.m -- LC1: geometric legality and contrast-response properties.
clear; clc; rng(2333);
HERE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(HERE,'..')));
OUT = fullfile(HERE,'..','results');
if ~exist(OUT,'dir'), mkdir(OUT); end
FIG = fullfile(HERE,'..','figures');
if ~exist(FIG,'dir'), mkdir(FIG); end
O1 = zeros(1,1); %#ok<NASGU>
%% LC1-a: symmetry group constraints
geo = {};
for d = [2 4 8 16 32]
    J = lorentz_J(d); R = diag([1, -ones(1,d)]);
    e_sym = max(abs(R'*J*R - J), [], 'all');
    e_sq  = max(abs(R*R - eye(d+1)), [], 'all');
    N = 200;
    rho = rand(1,N)*2; U = randn(d,N); U = U ./ vecnorm(U,2,1);
    X = [cosh(rho); sinh(rho).*U];
    rho2 = rand(1,N)*2; U2 = randn(d,N); U2 = U2 ./ vecnorm(U2,2,1);
    Y = [cosh(rho2); sinh(rho2).*U2];
    d_XY = lorentz_distance(X,Y); d_R = lorentz_distance(R*X,R*Y);
    e_iso = max(abs(d_XY - d_R));
    q = X(1,:).^2 - sum(X(2:end,:).^2,1);
    geo(end+1,:) = {d, e_sym, e_sq, e_iso, max(abs(q-1)), min(X(1,:))};
end
write_csv(fullfile(OUT,'lc1_geometry.csv'), ...
    {'d','sym_err','square_err','isometry_err','manifold_residual','min_time'}, geo);
%% LC1-b: two-point common / contrast vs analytic formulas (d=8)
d = 8;
pair_rows = {};
for rho = [0 0.1 0.5 1 2 3 4 6 8]
    for theta = linspace(0,pi,9)
        u1 = [1 zeros(1,d-1)]';
        u2 = [cos(theta), sin(theta), zeros(1,d-2)]';
        X = [cosh(rho); sinh(rho)*u1];
        Y = [cosh(rho); sinh(rho)*u2];
        RY = geodesic_reflect(Y);
        Com = lorentz_normalize_checked(X+Y);
        Con = lorentz_normalize_checked(X+RY);
        zx = X(2:end); zy = Y(2:end);
        rhoC = atanh(norm(zx-zy)/(X(1)+Y(1)));
        rhoC_ana = atanh(tanh(rho)*sin(theta/2));
        dXY = lorentz_distance(X,Y);
        d_mid = lorentz_distance(X,Com);
        mid_err = abs(d_mid - dXY/2);
        con_err = abs(rhoC - rhoC_ana);
        pair_rows(end+1,:) = {rho, theta, rhoC, rhoC_ana, con_err, dXY, d_mid, mid_err};
    end
end
write_csv(fullfile(OUT,'lc1_pair_response.csv'), ...
    {'rho','theta','rhoC','rhoC_analytic','contrast_err','d_XY','d_midpoint','midpoint_err'}, pair_rows);
%% LC1-c: identity, near-identity, exchange
X = [cosh(1.3); sinh(1.3)*[1;zeros(d-1,1)]];
Y = [cosh(0.8); sinh(0.8)*[0.6;0.8;zeros(d-2,1)]];
O = zeros(d+1,1); O(1) = 1;
id_err = max(abs(lorentz_normalize_checked(X+geodesic_reflect(X)) - O));
ex = lorentz_normalize_checked(X+geodesic_reflect(Y));
ey = lorentz_normalize_checked(Y+geodesic_reflect(X));
exch_space = max(abs(ex(2:end) + ey(2:end)));
exch_rad = abs(atanh(norm(ex(2:end))/ex(1)) - atanh(norm(ey(2:end))/ey(1)));
%% LC1-d: reference-origin sensitivity under shared boosts
origin_rows = {};
for rho = [1 2]
    X = [cosh(rho); sinh(rho)*[1;zeros(d-1,1)]];
    Y = [cosh(rho); sinh(rho)*[cos(0.7);sin(0.7);zeros(d-2,1)]];
    for strength = [0 0.25 0.5 1 2]
        for dir = {'parallel','orthogonal'}
            u = X(2:end)/norm(X(2:end));
            if strcmp(dir{1},'orthogonal')
                for j = 2:d, if abs(u(j)) < 1e-9, break; end; end %#ok<NASGU>
                u = [0; 1; zeros(d-2,1)]; u = u/norm(u);
            end
            v = strength*u;
            Xb = boost_point(X, v); Yb = boost_point(Y, v);
            d0 = lorentz_distance(X,Y); d1 = lorentz_distance(Xb,Yb);
            r0 = atanh(norm(X(2:end)-Y(2:end))/(X(1)+Y(1)));
            r1 = atanh(norm(Xb(2:end)-Yb(2:end))/(Xb(1)+Yb(1)));
            origin_rows(end+1,:) = {rho, strength, dir{1}, d0, d1, abs(d1-d0), r0, r1, (r1-r0)};
        end
    end
end
write_csv(fullfile(OUT,'lc1_origin_sensitivity.csv'), ...
    {'rho','boost','direction','d_before','d_after','d_drift','rhoC_before','rhoC_after','rhoC_delta'}, origin_rows);
%% LC1-e: small-radius local behaviour vs (z_x-z_y)/2
small_rows = {};
for r = [1e-3 1e-2 0.1 0.3]
    X = [cosh(r); sinh(r)*[1;zeros(d-1,1)]];
    Y = [cosh(r); sinh(r)*[cos(1.1);sin(1.1);zeros(d-2,1)]];
    Con = lorentz_normalize_checked(X+geodesic_reflect(Y));
    z_ref = (X(2:end)-Y(2:end))/2;
    err = norm(Con(2:end)-z_ref);
    small_rows(end+1,:) = {r, Con(1), err, err/max(r,eps)};
end
%% LC1-f: interference / ordering of true vs pseudo contrast responses
A = [];
lab = [];
for rho_bg = [0.5 1 2 4]
    for rep = 1:200
        u = randn(d,1); u = u/norm(u);
        Xb = [cosh(rho_bg); sinh(rho_bg)*u];
        % true change: direction along a fixed signal subspace
        s = [0.6;0.8;zeros(d-2,1)]; s = s/norm(s);
        Yt = [cosh(rho_bg); sinh(rho_bg)*(u) + 0.25*s];
        % pseudo: random high-frequency perturbation at the same magnitude
        rp = randn(d,1); rp = 0.25*rp/norm(rp);
        Yp = [cosh(rho_bg); sinh(rho_bg)*(u) + rp];
        Yt = Yt/norm(Yt(1)); %#ok<NASGU>
        % keep legality via normalization of the full point
        Yt = normalize_like(Yt); Yp = normalize_like(Yp);
        Ct = lorentz_normalize_checked(Xb+geodesic_reflect(Yt));
        Cp = lorentz_normalize_checked(Xb+geodesic_reflect(Yp));
        rt = atanh(norm(Ct(2:end))/Ct(1));
        rp2 = atanh(norm(Cp(2:end))/Cp(1));
        A(end+1,:) = [rt rp2];
        lab(end+1,:) = [1 0];
    end
end
% AUROC true vs pseudo (larger response = more change-like)
sc = [A(:,1); A(:,2)]; lb = [lab(:,1); lab(:,2)];
Mf = metrics_binary(sc, lb);
%% LC1-f2: response compression against common background radius (weak / strong)
comp_rows = {};
for rho_bg = [0.5 1 2 4]
    for delta = [0.25 0.8]
        ub = [1; zeros(d-1,1)];
        zb = sinh(rho_bg)*ub;
        Xb = lorentz_lift(reshape(zb,d,1));
        sdir = [0.6;0.8;zeros(d-2,1)]; sdir = sdir/norm(sdir);
        Y = lorentz_lift(reshape(zb + delta*sdir, d, 1));
        C = lorentz_normalize_checked(Xb+geodesic_reflect(Y));
        rhoC = atanh(norm(C(2:end))/C(1));
        plain = norm(Y(2:end)-Xb(2:end));
        comp_rows(end+1,:) = {rho_bg, delta, plain, rhoC, rhoC/delta};
    end
end
write_csv(fullfile(OUT,'lc1_compression.csv'), ...
    {'rho_bg','delta','plain_norm','rhoC','ratio_to_delta'}, comp_rows);
%% summary
fid = fopen(fullfile(OUT,'lc1_summary.txt'),'w');
fprintf(fid,'LC1 geometric checks (FP64, doc §8)\n');
fprintf(fid,'sym_err max=%.3e square_err max=%.3e isometry_err max=%.3e\n', ...
    max(cell2mat(geo(:,2))), max(cell2mat(geo(:,3))), max(cell2mat(geo(:,4))));
fprintf(fid,'pair contrast analytic err max=%.3e; midpoint err max=%.3e\n', ...
    max(cell2mat(pair_rows(:,5))), max(cell2mat(pair_rows(:,8))));
fprintf(fid,'identity err=%.3e exchange space=%.3e exchange radius=%.3e\n', id_err, exch_space, exch_rad);
fprintf(fid,'boost drift: d_H max=%.3e; rhoC delta range=[%.3e %.3e]\n', ...
    max(cell2mat(origin_rows(:,6))), min(cell2mat(origin_rows(:,9))), max(cell2mat(origin_rows(:,9))));
fprintf(fid,'small-radius contrast vs (zx-zy)/2 max abs err=%.3e\n', max(cell2mat(small_rows(:,3))));
fprintf(fid,'true-vs-pseudo response AUROC=%.4f\n', Mf.auroc);
fclose(fid);
%% figure: angle response at several radii
f = figure('Visible','off'); hold on; grid on;
styles = {'-o','-s','-^','-d','-v','-p','-h','-*','-x'};
i = 1;
for rr = [0.1 0.5 1 2 4 6 8]
    idx = cell2mat(pair_rows(:,1)) == rr;
    plot(cell2mat(pair_rows(idx,2)), cell2mat(pair_rows(idx,4)), styles{mod(i-1,9)+1}, 'LineWidth',1.2);
    i = i + 1;
end
xlabel('angle \theta'); ylabel('\rho_C'); title('contrast radius vs angle');
legend(string(num2str([0.1 0.5 1 2 4 6 8]')), 'Location','southeast');
saveas(f, fullfile(FIG,'lc1_angle_response.png'));
f2 = figure('Visible','off');
semilogy(cell2mat(geo(:,1)), cell2mat(geo(:,2)),'-o',cell2mat(geo(:,1)), cell2mat(geo(:,4)),'-s');
grid on; xlabel('d'); ylabel('error'); legend({'R^TJR-J','isometry'});
saveas(f2, fullfile(FIG,'lc1_symmetry.png'));
fprintf('LC1 done. max contrast err=%.3e, AUROC=%.3f\n', ...
    max(cell2mat(pair_rows(:,5))), Mf.auroc);

function Y = normalize_like(X)
q = X(1)^2 - sum(X(2:end).^2);
Y = X / sqrt(q);
end
