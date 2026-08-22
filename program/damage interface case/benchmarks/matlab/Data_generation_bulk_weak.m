% clc
% clear
%%Bulk part
B_lame1_w=20;B_lame2_w=17;%%lame1代表lamuda，lame2代表mu
% Number of data points for bulk
nDP_1  = 30;
nDP_2  = 30;
nDP_3  = 30;
nDP_4  = 30;

% -----------------------------------------------
% * * *   I S O T R O P I C    M O D E L    * * *
% -----------------------------------------------

% Data-set S (this data should comply with the boundary conditions)
F_xx=linspace(0.0001,2,nDP_1+1);
F_xy=linspace(-1,1,nDP_2+1);
F_yx=linspace(-1,1,nDP_3+1);
F_yy=linspace(0.0001,2,nDP_4+1);

k=0;
for i=1:nDP_1+1
    for j=1:nDP_2+1
        for m=1:nDP_3+1
            for n=1:nDP_4+1                            
                k=k+1;            
                F_tt(1,1,k)=F_xx(i);           
                F_tt(1,2,k)=F_xy(j);           
                F_tt(2,1,k)=F_yx(m);
                F_tt(2,2,k)=F_yy(n);
            end
        end
    end
end

k=0;
for j=1:((nDP_1+1)*(nDP_2+1)*(nDP_3+1)*(nDP_4+1))
    J_bulk=det(F_tt(:,:,j));
    if J_bulk>0
        k=k+1;
        F_w_prm(1,k)=F_tt(1,1,j);F_w_prm(2,k)=F_tt(1,2,j);F_w_prm(3,k)=F_tt(2,1,j);F_w_prm(4,k)=F_tt(2,2,j);
        P_tt=B_lame2_s*(F_tt(:,:,j)-inv(F_tt(:,:,j)'))+B_lame1_s*log(J_bulk)*inv(F_tt(:,:,j)');
        P_w_prm(1,k)=P_tt(1,1);P_w_prm(2,k)=P_tt(1,2);P_w_prm(3,k)=P_tt(2,1);P_w_prm(4,k)=P_tt(2,2);
    end
end

F_delta=[0.1 0.2;0.1 0.1];
P_delta=B_lame2_w*((F_delta+[1 0;0 1])-(inv(F_delta+[1 0;0 1]))')+B_lame1_w*log(det(F_delta+[1 0;0 1]))*inv(F_delta+[1 0;0 1])';
F_cc(1,1)=F_delta(1,1);F_cc(2,1)=F_delta(1,2);F_cc(3,1)=F_delta(2,1);F_cc(4,1)=F_delta(2,2);
P_cc(1,1)=P_delta(1,1);P_cc(2,1)=P_delta(1,2);P_cc(3,1)=P_delta(2,1);P_cc(4,1)=P_delta(2,2);
Kref=P_delta/F_delta;
Kref_w=zeros(4,4);
Kref_w(1,1)=Kref(1,1);Kref_w(1,3)=Kref(1,2);Kref_w(2,2)=Kref(1,1);Kref_w(2,4)=Kref(1,2);
Kref_w(3,1)=Kref(2,1);Kref_w(3,3)=Kref(2,2);Kref_w(4,2)=Kref(2,1);Kref_w(4,4)=Kref(2,2);
%add noise in the data set
%Stress_prm=Stress_prm+rand(3,((nDP_1+1)*(nDP_2+1)*(nDP_3+1))).*Stress_prm*1e-1;


% s \in S at Gauss points
% -----------------------
% Randomly assiging s\inS
% Matrix of random integers.

tnew=length(Ele_right);

RanMat = randi(length(P_w_prm), [tnew,ngp]);
% Initializing
F_w_str=zeros(4,tnes,ngp);
P_w_str=F_w_str;
% Assigning data randomnly
for i=1:tnew
    for j=1:ngp
        F_w_str(:,i,j)=F_w_prm(:,RanMat(i,j));
        P_w_str(:,i,j)=P_w_prm(:,RanMat(i,j));
        %%给初值赋零
        F_w_str(:,i,j)=[0;0;0;0];P_w_str(:,i,j)=[0;0;0;0];
    end
end

