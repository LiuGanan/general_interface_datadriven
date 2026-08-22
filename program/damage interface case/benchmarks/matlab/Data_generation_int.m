% clc
% clear

%%Interface part
% The reference mobility tensor (isotropy assumed) for interface.
Y0=5e5;
b=1.6;
%%界面面内材料参数
lame1=20;lame2=17;%%lame1代表lamuda，lame2代表mu
K_mem=2*lame2+lame1;%%薄膜刚度
Kn=29;Kt=29;Kp=100;
Kref_int=[Kt 0;0 Kn];%%2x2 elastic matrix for interface
% The set of conjugate quantities: s in S
% -----------------------------------------------
% * * *   I S O T R O P I C    M O D E L    * * *
% -----------------------------------------------

%%interface data set
ndt=30;ndn=100;ndam=300;
ndf1=30;ndf2=30; %%界面变形梯度

delta_t=linspace(-0.005,0.005,ndt+1);
delta_n=linspace(-0.01,0.05,ndn+1);

F_int_1=linspace(0.0001,2,ndf1+1);%%dtdt
F_int_2=linspace(-1,1,ndf2+1);%%dndt

dam=linspace(0,1,ndam+1);

k=0;
for i=1:ndt+1
    for j=1:ndn+1
        k=k+1;
        delta_tt(1,k)=delta_t(i);
        delta_tt(2,k)=delta_n(j);
    end
end
for i=1:ndam+1
    k=0;
    for j=1:((ndt+1)*(ndn+1))
        if delta_tt(2,j)<=0
            dn=0;
            dt=delta_tt(1,j);
        else
            dn=delta_tt(2,j);
            dt=delta_tt(1,j);
        end
        F_dam=b*(1-dam(i))^(b-1)*(0.5*Kn*dn^2+0.5*Kt*dt^2);
        if F_dam<=Y0        
            k=k+1;            
            delta_prm(1:2,k,i)=delta_tt(:,j);
            delta_prm(3,k,i)=dam(i);
            if delta_tt(2,j)<=0
                Trac_prm(1,k,i)=(1-dam(i))^b*Kt*delta_tt(1,j);
                Trac_prm(2,k,i)=Kp*delta_tt(2,j);
            else
                Trac_prm(1,k,i)=(1-dam(i))^b*Kt*delta_tt(1,j);
                Trac_prm(2,k,i)=(1-dam(i))^b*Kn*delta_tt(2,j);
            end
            %(1:2,k,i)=Trac_prm(1:2,k,i)+rand(2,1).*Trac_prm(1:2,k,i)*1e-2;
            Trac_prm(3,k,i)=dam(i);                        
        else
            cc=0;
            while 1
                cc=cc+1;
                F_temp=b*(1-dam(i+cc))^(b-1)*(0.5*Kn*dn^2+0.5*Kt*dt^2);
                if F_temp<=Y0||(i+cc)>ndam+1
                    break;
                else
                    continue;
                end
            end
            k=k+1;
            delta_prm(1:2,k,i)=delta_tt(:,j);
            delta_prm(3,k,i)=dam(i+cc);
            if delta_tt(2,j)<=0
                Trac_prm(1,k,i)=(1-dam(i+cc))^b*Kt*delta_tt(1,j);
                Trac_prm(2,k,i)=Kp*delta_tt(2,j);
            else
                Trac_prm(1,k,i)=(1-dam(i+cc))^b*Kt*delta_tt(1,j);
                Trac_prm(2,k,i)=(1-dam(i+cc))^b*Kn*delta_tt(2,j);
            end
            %Trac_prm(1:2,k,i)=Trac_prm(1:2,k,i)+rand(2,1).*Trac_prm(1:2,k,i)*1e-2;
            Trac_prm(3,k,i)=dam(i+cc);              
        end
    end
end

for i=1:ndam+1
    for j=1:k
        Trac_prm_new(1:2,j,i)=Trac_prm(1:2,j,i)/(1-Trac_prm(3,j,i))^b*(1-dam(i))^b;
        Trac_prm_new(3,j,i)=Trac_prm(3,j,i);
    end
end

k=0;
for i=1:ndf1+1
    for j=1:ndf2+1
        J_m_int=sqrt(F_int_1(i)^2+F_int_2(j)^2);
        if J_m_int>0        
            k=k+1;        
            F_m_prm(1,k)=F_int_1(i);F_m_prm(2,k)=0;F_m_prm(3,k)=F_int_2(j);F_m_prm(4,k)=0;        
            F_m_inv(1,1)=F_int_1(i)/(F_int_1(i)^2+F_int_2(j)^2);F_m_inv(1,2)=F_int_2(j)/(F_int_1(i)^2+F_int_2(j)^2);        
            F_m_inv(2,1)=0;F_m_inv(2,2)=0;                
            F_m_2x2(1,1)=F_int_1(i);F_m_2x2(2,1)=F_int_2(j);F_m_2x2(1,2)=0;F_m_2x2(2,2)=0;        
            P_m_2x2=lame2*(F_m_2x2-F_m_inv')+lame1*log(J_m_int)*F_m_inv';        
            P_m_prm(1,k)=P_m_2x2(1,1);P_m_prm(2,k)=P_m_2x2(1,2);P_m_prm(3,k)=P_m_2x2(2,1);P_m_prm(4,k)=P_m_2x2(2,2); %%局部表面应力与表面应变
        end
    end    
end

F_m_delta=[0.1 0;0.2 0];
F_m_t=F_m_delta+[1 0;0 0];            
F_m_t_inv(1,1)=F_m_t(1,1)/(F_m_t(1,1)^2+F_m_t(2,1)^2);F_m_t_inv(1,2)=F_m_t(2,1)/(F_m_t(2,1)^2+F_m_t(1,1)^2);                    
F_m_t_inv(2,1)=0;F_m_inv(2,2)=0;
J_m_t=sqrt(F_m_t(1,1)^2+F_m_t(2,1)^2);
P_m_delta=lame2*((F_m_t)-(F_m_t_inv)')+lame1*log(J_m_t)*(F_m_t_inv)';
F_cc(1,1)=F_m_delta(1,1);F_cc(2,1)=F_m_delta(1,2);F_cc(3,1)=F_m_delta(2,1);F_cc(4,1)=F_m_delta(2,2);
P_cc(1,1)=P_m_delta(1,1);P_cc(2,1)=P_m_delta(1,2);P_cc(3,1)=P_m_delta(2,1);P_cc(4,1)=P_m_delta(2,2);
K_mem=zeros(4,4);
K_mem(1,1)=P_m_delta(1,1)/F_m_delta(1,1);K_mem(3,3)=P_m_delta(2,1)/F_m_delta(2,1);
K_mem_inv=zeros(4,4);
K_mem_inv(1,1)=1/K_mem(1,1);K_mem_inv(3,3)=1/K_mem(3,3);
% s \in S at Gauss points
% -----------------------
% Randomly assiging s\inS
% Matrix of random integers.

tnei=length(Ele_int);

k=0;
for i=1:size(Trac_prm,2)
     if Trac_prm(3,i,1)==0&&Trac_prm(2,i,1)>=0
        k=k+1;
        ddd(:,k)=delta_prm(:,i,1);
        ttt(:,k)=Trac_prm(:,i,1);
        %%给初值赋零
        ddd(:,k)=[0;0;0];ttt(:,k)=[0;0;0];
    end
end
RanMat_int=randi(length(ttt),[tnei,ngp_int]);
RanMat_mem=randi(length(P_m_prm),[tnei,ngp_int]);
% Initializing
delta_str=zeros(2,tnei,ngp_int);
Trac_str=delta_str;
F_m_str=zeros(4,tnei,ngp_int);
P_m_str=F_m_str;
% Assigning data randomnly
for i=1:tnei
    for j=1:ngp_int
        delta_str(:,i,j)=ddd(1:2,RanMat_int(i,j));
        Trac_str(:,i,j)=ttt(1:2,RanMat_int(i,j));
        F_m_str(:,i,j)=F_m_prm(:,RanMat_mem(i,j));
        P_m_str(:,i,j)=P_m_prm(:,RanMat_mem(i,j));
    end
end