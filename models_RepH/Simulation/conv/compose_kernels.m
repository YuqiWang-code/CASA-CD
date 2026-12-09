function Wc = compose_kernels(W1, W2)
% DBB 变换 III: 1x1 卷积(无 pad) 后接 k×k 卷积 ≡ 单个 k×k 卷积
% W1: (1,1,Cin,Cmid), W2: (k,k,Cmid,Cout) -> Wc: (k,k,Cin,Cout)
[~,~,Cin,Cmid] = size(W1);
[k,~,Cmid2,Cout] = size(W2);
assert(Cmid==Cmid2, 'compose_kernels: Cmid 不匹配');
Wc = zeros(k,k,Cin,Cout);
for ci = 1:Cin
    for cm = 1:Cmid
        for co = 1:Cout
            Wc(:,:,ci,co) = Wc(:,:,ci,co) + conv2(W2(:,:,cm,co), W1(1,1,ci,cm), 'full');
        end
    end
end
end
