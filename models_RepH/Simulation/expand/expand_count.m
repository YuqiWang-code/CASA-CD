function m = expand_count(m)
% 统计训练图 / 部署图参数量（不含锚超参 s）
% count_branch 与 expand_fold 的折叠语义一一对应：
%   conv/dw 分支：核 + 偏置（DW 按 C 通道复制）+ bn 每通道 2 个
%   fan：e + β；diag：d；boost：sc(+Wb,xi)
%   lowrank：U + V + 2*out（g/be 各 out 个）
tp = 0; dp = 0;
for i = 1:numel(m.br)
    tp = tp + count_branch(m.br{i}, m.Cin);
end
if strcmp(m.kind,'spp') && isfield(m,'pw')
    for i = 1:numel(m.pw{1})
        tp = tp + count_branch(m.pw{1}{i}, m.Cin);   % 第二段：Cin->Cin 全通道
    end
end
switch m.kind
    case {'dw3','spp'}
        dp = dp + m.K^2*m.Cin + m.Cin;
    case 'pw1x1'
        dp = dp + m.Cin*m.Cout + m.Cout;
    otherwise  % temporal / pairfuse: 1x1 (2C->Cout)
        dp = dp + 2*m.Cin*m.Cout + m.Cout;
end
if strcmp(m.kind,'spp')
    dp = dp + m.Cin*m.Cin + m.Cin;
end
m.train_params = tp; m.deploy_params = dp; m.ratio = tp/dp;
end

function c = count_branch(b, C)
switch b.kind
    case 'fan'
        c = numel(b.e) + 1;
    case 'diag'
        c = numel(b.d);
    case 'boost'
        c = 2*numel(b.sc);
        if isfield(b,'Wb'), c = c + numel(b.Wb) + numel(b.xi); end
    case 'lowrank'
        c = numel(b.U) + numel(b.V) + 2*numel(b.g);
    otherwise
        if isfield(b,'dw') && b.dw
            if isfield(b,'real_kin'), kh = b.real_kin; kwd = b.real_kw; else kh = size(b.W,1); kwd = size(b.W,2); end
            c = (kh*kwd + 1)*C;                       % DW 单通道核按 C 复制
            if isfield(b,'has_bn') && b.has_bn
                c = c + 2*C;                          % bn 每通道 2 个
            end
        else
            c = numel(b.W) + numel(b.b);
            if isfield(b,'has_bn') && b.has_bn
                c = c + 2*numel(b.g);
            end
        end
end
end
