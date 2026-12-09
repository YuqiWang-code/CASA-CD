function fw = repconv_forward(Z, blk)
% 训练态前向：六分支切空间卷积 + 批统计 BN + α 加权和 + 逐像素 exp_o
% Z: (H,W,Cin,N) 切空间输入
% fw: .v (H,W,Cout,N) 切空间和 | .y (H,W,Cout+1,N) 流形输出
%     .u{i}, .mu{i}, .sig{i} 各分支 BN 批统计（折叠时复用）
[H,W,Cin,N] = size(Z);
al = blk.alpha; c = blk.c; Cout = blk.Cout;
ub = cell(6,1); mu = cell(6,1); sg = cell(6,1); ur = cell(6,1);

u1 = conv2d_forward(Z, blk.br{1}.W, blk.br{1}.b, 1, 1);
ur{1} = u1;
[ub{1}, mu{1}, sg{1}] = bn_map(u1, blk.br{1}.g, blk.br{1}.be);

u2 = conv2d_forward(Z, blk.br{2}.W, blk.br{2}.b, 0, 1);
ur{2} = u2;
[ub{2}, mu{2}, sg{2}] = bn_map(u2, blk.br{2}.g, blk.br{2}.be);

ur{3} = Z;
[ub{3}, mu{3}, sg{3}] = bn_map(Z, blk.br{3}.g, blk.br{3}.be);

Zq = conv2d_forward(Z, blk.br{4}.W1, blk.br{4}.b1, 0, 1);
u4 = conv2d_seq(Z, blk.br{4}.W1, blk.br{4}.b1, blk.br{4}.W2, blk.br{4}.b2, true);
ur{4} = u4;
[ub{4}, mu{4}, sg{4}] = bn_map(u4, blk.br{4}.g, blk.br{4}.be);

P = avgpool_same(Z, 3, 1);
u5 = conv2d_forward(P, blk.br{5}.W, blk.br{5}.b, 0, 1);
ur{5} = u5;
[ub{5}, mu{5}, sg{5}] = bn_map(u5, blk.br{5}.g, blk.br{5}.be);

u6 = conv2d_forward(Z, blk.br{6}.W, blk.br{6}.b, 2, 2);
ur{6} = u6;
[ub{6}, mu{6}, sg{6}] = bn_map(u6, blk.br{6}.g, blk.br{6}.be);

v = zeros(H,W,Cout,N);
for i = 1:6, v = v + al(i)*ub{i}; end

y = zeros(H,W,Cout+1,N);
for nb = 1:N
    for i = 1:H
        for j = 1:W
            y(i,j,:,nb) = exp_lorentz(squeeze(v(i,j,:,nb)), c);
        end
    end
end
fw = struct('v',v,'y',y,'u',{ub},'ur',{ur},'mu',{mu},'sig',{sg});
end
