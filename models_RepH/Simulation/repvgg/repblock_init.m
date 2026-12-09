function blk = repblock_init(n, c)
% LRepVGG Block 初始化（训练期多分支结构）
% 4 条分支：
%   1) full 分支（全矩阵 W + 偏置 + 切空间 BN）
%   2) diag 分支（"1x1" 对角矩阵 + 偏置，无 BN）
%   3) identity 分支（恒等 + 切空间 BN）
%   4) seq 分支（W2*W1 顺序复合 + 偏置 + 切空间 BN）
% 聚合：v = sum_i alpha_i * v_i（切空间和），输出 y = exp_o(v)
blk = struct(); blk.n = n; blk.c = c;

% 分支 1: full + BN
W = 0.25/sqrt(n)*randn(n); b = 0.1*randn(n,1);
bn = struct('gamma', 0.5+0.5*rand(n,1), 'beta', 0.2*randn(n,1), ...
            'mu', 0.1*randn(n,1), 'sigma', 0.5+0.5*rand(n,1));
blk.br = { struct('type','full','alpha',1.0,'has_bn',true,'W',W,'b',b,'bn',bn) };

% 分支 2: diag（欧氏 1x1 卷积的类比）
w = 0.3/sqrt(n)*randn(n,1); b2 = 0.1*randn(n,1);
blk.br{2} = struct('type','diag','alpha',0.5,'has_bn',false,'w',w,'b',b2);

% 分支 3: identity + BN
bn3 = struct('gamma',0.5+0.5*rand(n,1),'beta',0.1*randn(n,1), ...
             'mu',0.05*randn(n,1),'sigma',0.5+0.5*rand(n,1));
blk.br{3} = struct('type','identity','alpha',0.5,'has_bn',true,'bn',bn3);

% 分支 4: seq (W2*W1) + BN
W1 = 0.25/sqrt(n)*randn(n); W2 = 0.25/sqrt(n)*randn(n); b4 = 0.1*randn(n,1);
bn4 = struct('gamma',0.5+0.5*rand(n,1),'beta',0.1*randn(n,1), ...
             'mu',0.05*randn(n,1),'sigma',0.5+0.5*rand(n,1));
blk.br{4} = struct('type','seq','alpha',1.0,'has_bn',true,'W1',W1,'W2',W2,'b',b4,'bn',bn4);
end
