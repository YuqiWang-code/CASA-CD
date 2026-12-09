function blk = repconv_init(Cin, Cout, c, alpha, Cmid)
% 切空间重参数化卷积块初始化（六分支，全部带批统计 BN）
% 分支: 1 full 3x3 | 2 diag 1x1 | 3 identity(需 Cin==Cout) | 4 seq 1x1+3x3
%       | 5 pool avg3x3+1x1 | 6 dil 3x3(dil=2)
if nargin < 5, Cmid = 4; end
if nargin < 4, alpha = [1 .5 .5 .5 .5 .5]; end
assert(Cin==Cout, 'identity 分支要求 Cin==Cout');
blk = struct();
blk.Cin = Cin; blk.Cout = Cout; blk.c = c; blk.alpha = alpha(:);
sc = 0.3/sqrt(Cin*9);
blk.br{1}.W = sc*randn(3,3,Cin,Cout); blk.br{1}.b = 0.1*randn(1,Cout); blk.br{1}.type = 'full';
blk.br{2}.W = sc*randn(1,1,Cin,Cout); blk.br{2}.b = 0.1*randn(1,Cout); blk.br{2}.type = 'diag';
blk.br{3}.W = zeros(1,1,Cin,Cout);    blk.br{3}.b = zeros(1,Cout);    blk.br{3}.type = 'identity';
blk.br{4}.W1 = sc*randn(1,1,Cin,Cmid); blk.br{4}.b1 = 0.1*randn(1,Cmid);
blk.br{4}.W2 = sc*randn(3,3,Cmid,Cout); blk.br{4}.b2 = 0.1*randn(1,Cout); blk.br{4}.type = 'seq';
blk.br{5}.W = sc*randn(1,1,Cin,Cout); blk.br{5}.b = 0.1*randn(1,Cout); blk.br{5}.type = 'pool';
blk.br{6}.W = sc*randn(3,3,Cin,Cout); blk.br{6}.b = 0.1*randn(1,Cout); blk.br{6}.type = 'dil';
for i = 1:6
    blk.br{i}.g  = 0.5 + 0.5*rand(1,Cout);
    blk.br{i}.be = 0.05*randn(1,Cout);
end
end
