function Y = conv2d_forward(X, Wk, b, pad, dil)
% 通用卷积（循环实现，位置语义与 torch conv2d 一致）
% X: (H,W,Cin,N)  Wk: (k,k,Cin,Cout)  b: (1,Cout)
% 输出位置 i 对应输入窗 src = i + (u-1)*dil - pad（1-based，越界补零）
[Hx,Wx,Cin,N] = size(X);
[k,~,Cin2,Cout] = size(Wk);
assert(Cin==Cin2, 'conv2d_forward: Cin 不匹配');
Y = zeros(Hx,Wx,Cout,N);
for nb = 1:N
    for co = 1:Cout
        for i = 1:Hx
            for j = 1:Wx
                acc = b(co);
                for ci = 1:Cin
                    for u = 1:k
                        for v = 1:k
                            ii = i + (u-1)*dil - pad;
                            jj = j + (v-1)*dil - pad;
                            if ii>=1 && ii<=Hx && jj>=1 && jj<=Wx
                                acc = acc + X(ii,jj,ci,nb)*Wk(u,v,ci,co);
                            end
                        end
                    end
                end
                Y(i,j,co,nb) = acc;
            end
        end
    end
end
end
