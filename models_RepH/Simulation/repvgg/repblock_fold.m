function [Wbar, bbar, np_train, np_deploy] = repblock_fold(blk)
% LRepVGG 折叠：把全部训练分支折叠为单个切空间仿射层 (Wbar, bbar)
%   部署前向 y = exp_o(Wbar z + bbar) 与训练前向逐点等价（精确算术下）
% 返回训练期可学习参数数 np_train 与部署期参数数 np_deploy
n = blk.n; Wbar = zeros(n); bbar = zeros(n,1); np = 0;
for i = 1:numel(blk.br)
    br = blk.br{i};
    switch br.type
        case 'full',     W = br.W; b = br.b; np = np + numel(W) + numel(b);
        case 'diag',     W = diag(br.w); b = br.b; np = np + numel(br.w) + numel(b);
        case 'identity', W = eye(n); b = zeros(n,1);
        case 'seq',      W = br.W2*br.W1; b = br.b; np = np + numel(br.W1) + numel(br.W2) + numel(b);
        case 'pool',     W = br.P; b = br.b; np = np + numel(b);
        otherwise, error('unknown branch type: %s', br.type);
    end
    if br.has_bn
        [W, b] = fold_bn(W, b, br.bn);
        np = np + numel(br.bn.gamma) + numel(br.bn.beta);
    end
    Wbar = Wbar + br.alpha*W;
    bbar = bbar + br.alpha*b;
end
np_train = np; np_deploy = n*n + n;
end
