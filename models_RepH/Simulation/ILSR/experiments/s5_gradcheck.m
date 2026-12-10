%% dbg_s5.m — S5 冒烟：梯度数值校验 + 单组计时
clear; clc;
BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
d = 4; m = d+1;
st = RandStream('mt19937ar', 'Seed', 1);
D = s5_make_dict(d, 16, st);
X = sample_lorentz(d, 48, 2.0, st);
Mstar = s5_ilsr_target(d, st);
Y = lorentz_normalize(Mstar * X);

names = {'H-Rep','H-Plain-cone','H-Single-Isometry','H-Direct-dict','H-Rep-dict','E-Plain','E-Rep','H-Rep-R','H-Rep-B','H-Rep-Dup'};
for k = 1:numel(names)
    stg = RandStream('mt19937ar', 'Seed', 100+k);
    G = s5_group_init(names{k}, d, D, Mstar, stg);
    [L0, gr] = s5_group_loss(G, X, Y);
    % 数值梯度（只检查前两个参数块的少量坐标）
    err = 0; cnt = 0;
    for pi = 1:numel(G.params)
        P = G.params{pi};
        if numel(P) > 6
            idxs = round(linspace(1, numel(P), 6));
        else
            idxs = 1:numel(P);
        end
        for ii = idxs
            h = 1e-6;
            Gp = G; Gp.params{pi}(ii) = P(ii) + h;
            Gm = G; Gm.params{pi}(ii) = P(ii) - h;
            fd = (s5_group_loss(Gp, X, Y) - s5_group_loss(Gm, X, Y)) / (2*h);
            an = gr{pi}(ii);
            err = max(err, abs(fd - an) / max(1, abs(fd) + abs(an)));
            cnt = cnt + 1;
        end
    end
    tic; for r = 1:20; s5_group_loss(G, X, Y); end; tt = toc/20;
    fprintf('%-18s loss=%.4e  grad_err=%.2e (%d coords)  %.4f ms/step\n', names{k}, L0, err, cnt, tt*1e3);
end
