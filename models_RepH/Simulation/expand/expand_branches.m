function outs = expand_branches(m, X, minus)
% 返回训练图各分支输出（cell），供知识分析（E4）
if nargin < 3, minus = []; end
outs = cell(1, numel(m.br));
for i = 1:numel(m.br)
    outs{i} = expand_apply_branch(m.br{i}, X, minus);
end
end
