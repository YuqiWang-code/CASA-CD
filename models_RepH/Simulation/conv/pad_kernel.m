function Wp = pad_kernel(W, Kdep)
% DBB 变换 VI: k×k 核中心放置进 Kdep×Kdep 核
% W: (k,k,Cin,Cout) -> Wp: (Kdep,Kdep,Cin,Cout)
[k,~,Cin,Cout] = size(W);
Wp = zeros(Kdep,Kdep,Cin,Cout);
o = floor((Kdep-k)/2);
Wp(o+(1:k), o+(1:k), :, :) = W;
end
