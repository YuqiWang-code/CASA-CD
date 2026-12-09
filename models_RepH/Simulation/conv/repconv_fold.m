function [Wbar, bbar] = repconv_fold(blk, fw, Z) %#ok<INUSD>
% 训练态六分支 -> 部署态单个 5x5 稠密卷积核（pad=2, dil=1）+ 偏置
% 分支折叠规则:
%   full   : RepVGG Eq(3) BN 折叠, 核 3x3 -> 中心放置 5x5
%   diag   : 1x1 核中心放置
%   identity: 中心对角 1x1 (DBB 变换 VI)
%   seq    : DBB III compose_kernels + Eq(13) bias 传播 + BN 折叠
%   pool   : DBB V avgpool -> 1/9 均匀核
%   dil    : UniRepLKNet Eq(1) 空洞核稠密化 (1:2:5 放置)
al = blk.alpha; Cin = blk.Cin; Cout = blk.Cout; Kdep = 5;
Wbar = zeros(Kdep,Kdep,Cin,Cout); bbar = zeros(1,Cout);

% 1 full
W1 = pad_kernel(blk.br{1}.W, Kdep);
s1 = blk.br{1}.g ./ fw.sig{1};
Wbar = Wbar + al(1)*scale_kernel(W1, s1);
bbar = bbar + al(1)*(s1.*(blk.br{1}.b - fw.mu{1}) + blk.br{1}.be);

% 2 diag (1x1)
W2 = pad_kernel(blk.br{2}.W, Kdep);
s2 = blk.br{2}.g ./ fw.sig{2};
Wbar = Wbar + al(2)*scale_kernel(W2, s2);
bbar = bbar + al(2)*(s2.*(blk.br{2}.b - fw.mu{2}) + blk.br{2}.be);

% 3 identity (中心对角)
W3 = zeros(Kdep,Kdep,Cin,Cout);
for ci = 1:Cin, W3(3,3,ci,ci) = 1; end
s3 = blk.br{3}.g ./ fw.sig{3};
Wbar = Wbar + al(3)*scale_kernel(W3, s3);
bbar = bbar + al(3)*(s3.*(0 - fw.mu{3}) + blk.br{3}.be);

% 4 seq (DBB III + Eq13)
Wc = compose_kernels(blk.br{4}.W1, blk.br{4}.W2);
bc = compose_bias(blk.br{4}.b1(:), blk.br{4}.b2(:), blk.br{4}.W2);
W4 = pad_kernel(Wc, Kdep);
s4 = blk.br{4}.g ./ fw.sig{4};
Wbar = Wbar + al(4)*scale_kernel(W4, s4);
bbar = bbar + al(4)*(s4.*(bc' - fw.mu{4}) + blk.br{4}.be);

% 5 pool (DBB V: 1x1 核 /9 铺成 3x3)
W5 = zeros(Kdep,Kdep,Cin,Cout);
W5(2:4, 2:4, :, :) = repmat(blk.br{5}.W / 9, [3 3 1 1]);
s5 = blk.br{5}.g ./ fw.sig{5};
Wbar = Wbar + al(5)*scale_kernel(W5, s5);
bbar = bbar + al(5)*(s5.*(blk.br{5}.b - fw.mu{5}) + blk.br{5}.be);

% 6 dil (UniRepLKNet Eq(1): 3x3 dil=2 -> 5x5 稠密, 奇位置放置)
W6 = zeros(Kdep,Kdep,Cin,Cout);
W6(1:2:5, 1:2:5, :, :) = blk.br{6}.W;
s6 = blk.br{6}.g ./ fw.sig{6};
Wbar = Wbar + al(6)*scale_kernel(W6, s6);
bbar = bbar + al(6)*(s6.*(blk.br{6}.b - fw.mu{6}) + blk.br{6}.be);
end
