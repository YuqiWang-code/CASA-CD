%% lr4_response.m -- LR4: local structures, weak changes, direction selectivity.
% ASCII only. Compares E-Diff, global Lorentz contrast, local-reference
% contrast, geodesic distance and 4-neighbour fusion under controlled
% structure, background radius R and true geodesic change r.
clear; clc;
H = core_local();
this = fileparts(mfilename('fullpath'));
outdir = fullfile(this, '..', 'results');
figdir = fullfile(this, '..', 'figures');
if ~exist(outdir,'dir'); mkdir(outdir); end
if ~exist(figdir,'dir'); mkdir(figdir); end
d = 8; S = 32; rng(7);
ub = randn(d,1); ub = ub/norm(ub);
e1 = [1; zeros(d-1,1)]; e1 = e1 - (e1'*ub)*ub; e1 = e1/norm(e1);
e2 = randn(d,1); e2 = e2 - (e2'*ub)*ub; e2 = e2 - (e2'*e1)*e1; e2 = e2/norm(e2);
e45 = (e1 + e2)/sqrt(2);
[I, J] = ndgrid(1:S, 1:S);
scen = {};
scen{end+1} = struct('name','const',  'mask', false(S));
scen{end+1} = struct('name','h_edge', 'mask', I >= S/2);
scen{end+1} = struct('name','v_edge', 'mask', J >= S/2);
scen{end+1} = struct('name','diag',   'mask', (I + J) > S);
scen{end+1} = struct('name','thin',   'mask', I == round(S/2));
scen{end+1} = struct('name','small',  'mask', (I>=S/2-1)&(I<=S/2+2)&(J>=S/2-1)&(J<=S/2+2));
m1 = false(S); m1(S/2,S/2) = true;
scen{end+1} = struct('name','noise',  'mask', m1);
pm = false(S); pm(randperm(S*S, round(0.1*S*S))) = true;
scen{end+1} = struct('name','pseudo', 'mask', pm);

rows = {}; selrows = {};
Rs = [0.5 1 2 4]; rs = [0.05 0.10 0.25];
fprintf('LR4 response study (d=%d, S=%d, FP64). resp_change / resp_bg / ratio(r).\n', d, S);
methods = {'E-Diff','H-Global','H-Distance','H-Local','H-Fuse'};
for si = 1:numel(scen)
  sc = scen{si};
  for R = Rs
    zbg = R*ub;
    for r = rs
      dirs = {e1, e45}; dirnames = {'e1','e45'};
      for qi = 1:2
        edir = dirs{qi};
        X = zeros(d+1, S, S);
        for i = 1:S; for j = 1:S
          z = zbg;
          if sc.mask(i,j); z = exp_dir(z, r, edir); end
          X(:,i,j) = [sqrt(1+z'*z); z];
        end; end
        for ax = 1:2
          if ax==1; ofs=[0 1]; an='h'; else; ofs=[1 0]; an='v'; end
          chg = []; bg = [];
          for i = 1:S-ofs(1); for j = 1:S-ofs(2)
            m1v = sc.mask(i,j); m2v = sc.mask(i+ofs(1),j+ofs(2));
            out = pair_resp(X(:,i,j), X(:,i+ofs(1),j+ofs(2)));
            if m1v ~= m2v; chg(end+1,:) = out; else; bg(end+1,:) = out; end %#ok<SAGROW>
          end; end
          if isempty(chg); continue; end
          mc = mean(chg,1); mb = mean(bg,1);
          % 4-neighbour fusion on interior pixels (mask-uniform and crossing)
          fuse_c = []; fuse_b = [];
          for i = 2:S-1; for j = 2:S-1
            Sf = zeros(d+1,1);
            for o = [[0 1];[0 -1];[1 0];[-1 0]]'
              q1 = i+o(1); q2 = j+o(2);
              U = bmu_apply(X(:,i,j), X(:,q1,q2));
              Rv = U; Rv(2:end) = -Rv(2:end);
              Sf = Sf + ([1; zeros(d,1)] + Rv);
            end
            Sf = Sf/4;
            v = rho(Sf);
            if sc.mask(i,j) == sc.mask(i+ofs(1),j+ofs(2)); fuse_b(end+1) = v; else fuse_c(end+1) = v; end %#ok<SAGROW>
          end; end
          mc(5) = mean(fuse_c); mb(5) = mean(fuse_b);
          for k = 1:5
            rows{end+1} = {sc.name, num_str(R), num_str(r), an, dirnames{qi}, ...
                methods{k}, num_str(mc(k)), num_str(mb(k))};
            fprintf('%-7s R=%.1f r=%.2f %s%s %-10s chg=%.3e bg=%.3e ratio=%.3f\n', ...
                sc.name, R, r, an, dirnames{qi}, methods{k}, mc(k), mb(k), mc(k)/max(r,eps));
          end
          if strcmp(an,'h') && qi==1
            selrows{end+1} = {sc.name, num_str(R), num_str(r), ...
                num_str(mc(2)), num_str(mc(4)), num_str(mc(3))};
          end
        end
      end
    end
  end
end
write_csv_local(fullfile(outdir,'lr4_cases.csv'), ...
  {'scenario','R','r','axis','dir','method','resp_change','resp_bg'}, rows);
write_csv_local(fullfile(outdir,'lr4_ratio.csv'), ...
  {'scenario','R','r','H_Global','H_Local','H_Distance'}, selrows);
fprintf('wrote lr4_cases.csv (%d rows) and lr4_ratio.csv\n', numel(rows));

% figure: weak-change ratio vs background radius (h_edge, r=0.05, e1, h pairs)
sel = {};
for k = 1:numel(rows)
  rr = rows{k};
  if strcmp(rr{1},'h_edge') && strcmp(rr{4},'h') && strcmp(rr{5},'e1') && abs(str2double(rr{3})-0.05)<1e-9
    sel{end+1} = rr;
  end
end
if ~isempty(sel)
  Rv = cellfun(@str2double, cellfun(@(x) x{2}, sel, 'UniformOutput', false));
  mv = containers.Map();
  for k = 1:numel(sel)
    mname = sel{k}{6};
    if ~isKey(mv, mname); mv(mname) = []; end
    mv(mname) = [mv(mname); str2double(sel{k}{7})/0.05];
  end
  f = figure('Visible','off','Position',[100 100 700 450]);
  hold on; grid on;
  ks = keys(mv); styles = {'-o','-s','-^','-d','-v'};
  for k = 1:numel(ks)
    plot(Rv, mv(ks{k}), styles{min(k,numel(styles))}, 'LineWidth', 1.5, 'DisplayName', ks{k});
  end
  xlabel('background radius R'); ylabel('response / true geodesic r');
  title('LR4 weak change (h-edge, r=0.05, horizontal pairs)');
  legend('Location','best'); print(f,'-dpng','-r120',fullfile(figdir,'lr4_weak.png')); close(f);
end

function z2 = exp_dir(z, r, e)
t = sqrt(1 + z'*z);
u = [(z'*e)/t; e];
nrm = sqrt(max(1 - (z'*e)^2/(1+z'*z), 1e-15));
w = u/nrm;
X = [t; z];
Y = cosh(r)*X + sinh(r)*w;
z2 = Y(2:end);
end

function out = pair_resp(X, Y)
d = numel(X)-1;
out = zeros(1,4);
out(1) = norm(X(2:end)-Y(2:end));
Rv = reflect(Y);
out(2) = rho(X + Rv);
out(3) = lorentz_d(X, Y);
U = bmu_apply(X, Y);
out(4) = rho([1; zeros(d,1)] + reflect(U));
end

function r = rho(S)
q = S(1)^2 - sum(S(2:end).^2);
if q <= 0; r = NaN; return; end
t = S(1); nz = norm(S(2:end));
r = atanh(min(nz/max(t,eps), 1-eps));
end

function D = lorentz_d(X, Y)
qX = X(1)^2 - sum(X(2:end).^2); qY = Y(1)^2 - sum(Y(2:end).^2);
c = qX*qY;
ch = (X(1)*Y(1) - sum(X(2:end).*Y(2:end)))/sqrt(max(c,eps));
D = acosh(max(ch, 1));
end

function write_csv_local(path, header, rows)
fid = fopen(path, 'w');
fprintf(fid, '%s\n', strjoin(header, ','));
for k = 1:numel(rows)
  c = rows{k}; out = cell(1, numel(c));
  for j = 1:numel(c)
    v = c{j};
    if ischar(v); out{j} = v;
    elseif isnumeric(v); out{j} = num_str(v);
    else; out{j} = ''; end
  end
  fprintf(fid, '%s\n', strjoin(out, ','));
end
fclose(fid);
end

function s = num_str(x)
if isinf(x); s = 'Inf'; return; end
if isnan(x); s = 'NaN'; return; end
s = sprintf('%.17g', x);
s = strrep(s, 'e+', 'e'); s = strrep(s, 'e0', 'e'); s = strrep(s, 'e-0', 'e-');
end

function Rv = reflect(V)
Rv = V; Rv(2:end) = -Rv(2:end);
end

function W = bmu_apply(mu, V)
t = mu(1); z = mu(2:end); s = V(1); w = V(2:end);
zw = z'*w;
W = [t*s - zw; -s*z + w + (zw/(1+t))*z];
end
