function probe_temporal()
BASE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(BASE,'..')));
rng(0,'twister');
m = expand_init('temporal', 8, 8);
m = local_perturb(m);
X = randn(8,8,16,2);
minus = 0.3*randn(8,8,8,2);
y1 = expand_forward(m, X, minus); mf = expand_fold(m); y2 = expand_deploy(mf, X, []);
fprintf('all absdiff=%.3e\n', max(abs(y1(:)-y2(:))));
for i = 1:numel(m.br)
    m2 = m; m2.br = {m.br{i}};
    y1 = expand_forward(m2, X, minus); mf2 = expand_fold(m2); y2 = expand_deploy(mf2, X, []);
    fprintf('br%02d %-10s absdiff=%.3e\n', i, m.br{i}.kind, max(abs(y1(:)-y2(:))));
end
end

function m = local_perturb(m)
for i = 1:numel(m.br)
    m.br{i} = local_perturb_one(m.br{i});
end
end

function b = local_perturb_one(b)
switch b.kind
    case 'fan'
        b.e = randn(size(b.e)); b.e = b.e/norm(b.e); b.gam = 0.3*randn;
    case 'diag'
        b.d = 0.2*randn(size(b.d));
    case 'boost'
        if isfield(b,'Wb')
            b.Wb = 0.1*randn(size(b.Wb)); b.xi = 0.2*randn(size(b.xi));
        else
            b.sc = 0.9 + 0.1*randn(size(b.sc)); b.sh = 0.05*randn(size(b.sh));
        end
    case 'lowrank'
        b.U = 0.1*randn(size(b.U)); b.V = 0.1*randn(size(b.V));
        b.g = 0.8 + 0.2*rand(size(b.g)); b.be = 0.05*randn(size(b.be));
        b.mu = 0.1*randn(size(b.mu)); b.sg = 0.5 + rand(size(b.sg));
    otherwise
        b.W = 0.2*randn(size(b.W)); b.b = 0.05*randn(size(b.b));
        if b.has_bn
            b.g = 0.8 + 0.2*rand(size(b.g)); b.be = 0.05*randn(size(b.be));
            b.mu = 0.1*randn(size(b.mu)); b.sg = 0.5 + rand(size(b.sg));
        end
end
end
