%% TRANSIENT DATA-DRIVEN SOLVER FOR MECHANICAL COHESIVE INTERFACE.
%  ------------
% Author: Lizhenhui Zhou      
% Created: 21-Jan-2024

%% Initializing Code

clear; 
clc; 
close all;
format long;

path(pathdef);
addpath FECore/ ABAQUS_FILE/ PreProcessing_abaqus/


%% Pre-Processing

% .inp file in ABAQUS_FILE/
filename = 'Square_interface';

% Scale .geo file lengths
sc = 1;
run('MeshData_inp');

% TEMPORAL DISCRETIZATION
%
% Total Time
T    = 1;
% Number of time steps
nTs  = 1;
% Time Step Size
dT   = T/nTs;
% Time iterator
tItrt= 0:dT:T;

%% Initializing Finite Element

ngp = 4; %%体单元的积分点数目
ngp_int=2; %%界面单元的积分点数目

alpha_m=0.8;%%界面梯度相关项

run('GaussQuadrature');

run('ShapeFunctions');

%% Initializing DATA-DRIVEN.

run('Data_generation_bulk_strong');
run('Data_generation_bulk_weak');
run('Data_generation_int');

% Maximum Iteration.
maxIter = 100;

% Tolerance and distance value. 
tol     = eps;
prvDis  = 1;



%% Finite Element Calculations                           
run('FECore');                           
run('FE_Mat_Vec'); 

%% Boundary Conditions
% Prescribed nodes
[~,loc]=ismember(Left_nodes,nitrt);
for i=1:length(loc)
    pmu(2*i-1,1)=2*loc(i)-1;
    pmu(2*i,1)=2*loc(i);
end
[~,loc]=ismember(Right_nodes,nitrt);
for i=1:length(loc)
    ll=length(pmu);
    pmu(ll+1,1)=2*loc(i)-1;
    pmu(ll+2,1)=2*loc(i);
end
% [~,loc]=ismember(Bottom_nodes,nitrt);
% for i=1:length(loc)
%     ll=length(pmu);
%     pmu(ll+1,1)=2*loc(i);
% end
nitrtu=1:2*length(nitrt);
nitrtu=nitrtu';
% Free nodes-mu
fmu = setdiff(nitrtu,pmu);

%    Lam    
% ---------
% Prescribed nodes
plu = pmu;
% Free nodes
flu = setdiff(nitrtu,plu);
% P A T I T I O N I N G 
% ----->

% Force Vector
rFu=zeros(2*tnn,1);rFup=rFu(plu,1);rFfu=rFu(flu,1);
% <-----

% Initialize U and Lamu
U  = zeros(2*tnn,length(tItrt));
Lamu = U;
[tf,loc]=ismember(Right_nodes,nitrt);
for i=1:length(loc)
    locu(i,1)=2*loc(i)-1;
end
BD=T*0.05;
for i=1:length(tItrt)
     U(locu,i)=(i-1)*BD/nTs;    
end


%% Transient Data Driven Solver
delta_store=zeros(2,length(Ele_int),ngp_int,length(tItrt));
Trac_store=zeros(2,length(Ele_int),ngp_int,length(tItrt));
Dstore=ones(length(Ele_int),ngp_int,length(tItrt));
D_temp=zeros(length(Ele_int),ngp_int);
dam_c=zeros(tne,ngp,length(tItrt));
dam_temp=zeros(tne,ngp);
% Time Stepping (Euler Backward).
for n = 2 : length(tItrt)
    disp(['Time Step:' num2str(n)])   
    k = 1;
    prvStress=zeros(3,1);
    prvStrain=zeros(3,1);
    prvStress_m=zeros(1,1);
    prvStrain_m=zeros(1,1);
    % Main data driven loop
    while k < maxIter
        value_nodes=zeros(tnn,1);
        weight_nodes=zeros(tnn,1);        
        num_of_unconverged_mps=0;
        bs=0;%couting strong bulk element
        bw=0;%couting weak bulk element 
        ii=0;%counting interface element                
        % Solve for U
        U(fmu,n) =decomposition(barK_M(fmu,fmu))\ (barFu_str(fmu)-barK_M(fmu,pmu)*U(pmu,n));
        % Solve for Lamu
        Lamu(flu,n) = decomposition(barK_M(flu,flu)) \ (rFfu+barFf_str(flu)-barK_M(flu,plu)*Lamu(plu,n)); 
        % <-----
        % Initializing
        Dis = 0;
        barFu_str = zeros(2*tnn,1);        
        barFf_str = zeros(2*tnn,1);
                
        % Element loop.
        for en = 1 : tne
            % Calling the global node numbering
            gnn = egnn(en,:);
           %%strong bulk part
            if(ismember(eitrt(en),Ele_left))
                bs=bs+1;
                [tf,loc]=ismember(gnn,nitrt); 
                numforu(1)=loc(1)*2-1;numforu(2)=loc(1)*2;
                numforu(3)=loc(2)*2-1;numforu(4)=loc(2)*2;
                numforu(5)=loc(3)*2-1;numforu(6)=loc(3)*2;
                numforu(7)=loc(4)*2-1;numforu(8)=loc(4)*2;         
                xy_m(1,1)=xy(loc(1),1);xy_m(2,1)=xy(loc(1),2);xy_m(3,1)=xy(loc(2),1);xy_m(4,1)=xy(loc(2),2);               
                xy_m(5,1)=xy(loc(3),1);xy_m(6,1)=xy(loc(3),2);xy_m(7,1)=xy(loc(4),1);xy_m(8,1)=xy(loc(4),2);   
                for gs = 1 : ngp                                          
                    prvStrain=F_s_str(:,bs,gs);
                    prvStress=P_s_str(:,bs,gs);
                    % Calculating local states at (k) 
                    % -------------------------------           
                    F_s=Bm(:,:,en,gs)'*(U(numforu,n)+xy_m);
                    P_s=P_s_str(:,bs,gs)+Kref_s*(Bm(:,:,en,gs)' * Lamu(numforu,n));                               
                    % DISTANCE %%对应的行向量相乘
                    Pi =0.5*dot((  F_s'-F_s_prm')*Kref_s,(F_s'-F_s_prm'),2)+...
                        0.5*dot((  P_s'-P_s_prm')*(inv(Kref_s)),(P_s'-P_s_prm'),2);
                    % Finding s\inS which minimizes distance
                    [gpDis, indx] = min(Pi);            
                    % Integrating global Distances
                    Dis = Dis + gpDis*glw(gs)*detJcbn(en,gs);           
                    % Assiging new gradMu_str and tenJ_str
                    F_s_str(:,bs,gs)=F_s_prm(:,indx);
                    P_s_str(:,bs,gs)=P_s_prm(:,indx);                                         
                    convergence_value=norm(prvStrain-F_s_str(:,bs,gs))+norm(prvStress-P_s_str(:,bs,gs));
                     if convergence_value>1e-8
                        num_of_unconverged_mps=num_of_unconverged_mps+1; 
                     end
                      %Force Vector for U problem
                     barFu_str(numforu,1)= barFu_str(numforu,1)+Bm(:,:,en,gs)*Kref_s*(F_s_str(:,bs,gs))*glw(gs)*detJcbn(en,gs)-Bm(:,:,en,gs)*Kref_s*Bm(:,:,en,gs)'*xy_m*glw(gs)*detJcbn(en,gs);
                      %Force Vector for Lamu problem                          
                     barFf_str(numforu,1)= barFf_str(numforu,1)+-1*Bm(:,:,en,gs)*P_s_str(:,bs,gs)*glw(gs)*detJcbn(en,gs);

                     
                     value_nodes(loc,1)=value_nodes(loc,1)+0*glw(gs)*detJcbn(en,gs)/4;
                     weight_nodes(loc,1)=weight_nodes(loc,1)+glw(gs)*detJcbn(en,gs)/4;
                end
            end
           %%weak bulk part
            if(ismember(eitrt(en),Ele_right))
                bw=bw+1;
                [tf,loc]=ismember(gnn,nitrt); 
                numforu(1)=loc(1)*2-1;numforu(2)=loc(1)*2;
                numforu(3)=loc(2)*2-1;numforu(4)=loc(2)*2;
                numforu(5)=loc(3)*2-1;numforu(6)=loc(3)*2;
                numforu(7)=loc(4)*2-1;numforu(8)=loc(4)*2;
                xy_m(1,1)=xy(loc(1),1);xy_m(2,1)=xy(loc(1),2);xy_m(3,1)=xy(loc(2),1);xy_m(4,1)=xy(loc(2),2);               
                xy_m(5,1)=xy(loc(3),1);xy_m(6,1)=xy(loc(3),2);xy_m(7,1)=xy(loc(4),1);xy_m(8,1)=xy(loc(4),2); 
                
                for gs = 1 : ngp                                          
                    prvStrain=F_w_str(:,bw,gs);
                    prvStress=P_w_str(:,bw,gs);
                    % Calculating local states at (k) 
                    % -------------------------------           
                    F_w=Bm(:,:,en,gs)'*(U(numforu,n)+xy_m);
                    P_w=P_w_str(:,bw,gs)+Kref_w*(Bm(:,:,en,gs)' * Lamu(numforu,n));                               
                    % DISTANCE %%对应的行向量相乘
                    Pi =0.5*dot((  F_w'-F_w_prm')*Kref_w,(F_w'-F_w_prm'),2)+...
                        0.5*dot((  P_w'-P_w_prm')*(inv(Kref_w)),(P_w'-P_w_prm'),2);
                    % Finding s\inS which minimizes distance
                    [gpDis, indx] = min(Pi);            
                    % Integrating global Distances
                    Dis = Dis + gpDis*glw(gs)*detJcbn(en,gs);           
                    % Assiging new gradMu_str and tenJ_str
                    F_w_str(:,bw,gs)=F_w_prm(:,indx);
                    P_w_str(:,bw,gs)=P_w_prm(:,indx);                                         
                    convergence_value=norm(prvStrain-F_w_str(:,bw,gs))+norm(prvStress-P_w_str(:,bw,gs));
                     if convergence_value>1e-8
                        num_of_unconverged_mps=num_of_unconverged_mps+1; 
                     end
                      %Force Vector for U problem
                     barFu_str(numforu,1)= barFu_str(numforu,1)+Bm(:,:,en,gs)*Kref_w*(P_w_str(:,bw,gs))*glw(gs)*detJcbn(en,gs)-Bm(:,:,en,gs)*Kref_w*Bm(:,:,en,gs)'*xy_m*glw(gs)*detJcbn(en,gs);
                      %Force Vector for Lamu problem                          
                     barFf_str(numforu,1)= barFf_str(numforu,1)+-1*Bm(:,:,en,gs)*P_w_str(:,bw,gs)*glw(gs)*detJcbn(en,gs);

                     
                     value_nodes(loc,1)=value_nodes(loc,1)+0*glw(gs)*detJcbn(en,gs)/4;
                     weight_nodes(loc,1)=weight_nodes(loc,1)+glw(gs)*detJcbn(en,gs)/4;
                end
            end
           %%interface part
            if(ismember(eitrt(en),Ele_int))
                ii=ii+1;
                [tf,loc]=ismember(gnn,nitrt);
                numforu(1)=loc(1)*2-1;numforu(2)=loc(1)*2;
                numforu(3)=loc(2)*2-1;numforu(4)=loc(2)*2;
                numforu(5)=loc(3)*2-1;numforu(6)=loc(3)*2;
                numforu(7)=loc(4)*2-1;numforu(8)=loc(4)*2;
                xy_m(1,1)=xy(loc(1),1);xy_m(2,1)=xy(loc(1),2);xy_m(3,1)=xy(loc(2),1);xy_m(4,1)=xy(loc(2),2);               
                xy_m(5,1)=xy(loc(3),1);xy_m(6,1)=xy(loc(3),2);xy_m(7,1)=xy(loc(4),1);xy_m(8,1)=xy(loc(4),2); 
                  
                for gs = 1 : ngp_int
                    prvStrain(1:2,1)=delta_str(:,ii,gs);
                    prvStress(1:2,1)=Trac_str(:,ii,gs); 
                    prvStrain_m=F_m_str(:,ii,gs);
                    prvStress_m=P_m_str(:,ii,gs);
                    % Calculating local states at (k) 
                    dd=Dstore(ii,gs,n-1);
                    
                    delta(:,ii,gs)=Bm(:,1:2,en,gs)'*U(numforu,n);
                    Trac(:,ii,gs)=Trac_str(:,ii,gs)+Kref_int*(Bm(:,1:2,en,gs)' * Lamu(numforu,n)); 
                    Trac_new(:,ii,gs)=(1-dam(dd))^b*Kref_int*delta(:,ii,gs);
                    
                    F_m(:,ii,gs)=Bm_m(:,:,ii,gs)'*(U(numforu,n)+xy_m);                    
                    F_m(2,ii,gs)=0;F_m(4,ii,gs)=0;
                    P_m(:,ii,gs)=P_m_str(:,ii,gs)+K_mem*(Bm_m(:,:,ii,gs)' * Lamu(numforu,n));
                    P_m(2,ii,gs)=0;P_m(4,ii,gs)=0;
                    
                    % DISTANCE %%对应的行向量相乘                    
                    Pi =0.5*dot((delta(:,ii,gs)-delta_prm(1:2,:,dd))'*(Kref_int),(delta(:,ii,gs)-delta_prm(1:2,:,dd))',2)+...
                        0.5*dot((Trac_new(:,ii,gs)-Trac_prm_new(1:2,:,dd))'*(inv(Kref_int)),(Trac_new(:,ii,gs)-Trac_prm_new(1:2,:,dd))',2);
                    
                    Pi2 =0.5*dot((F_m(:,ii,gs)-F_m_prm)'*(K_mem),(F_m(:,ii,gs)-F_m_prm)',2)+...
                         0.5*dot((P_m(:,ii,gs)-P_m_prm)'*(K_mem_inv),(P_m(:,ii,gs)-P_m_prm)',2);                    
                     % Finding s\inS which minimizes distance.
                    [gpDis, indx] = min(Pi);
                    [gpDis2, indx2] = min(Pi2);
                    dam_temp(en,gs)=delta_prm(3,indx,dd);
                    [~,dloc]=ismember(delta_prm(3,indx,dd),dam);
                    D_temp(ii,gs)=dloc;
                    % Integrating global Distances
                    Dis = Dis + gpDis*gw(gs)*detJcbn(en,gs)+gpDis2*gw(gs)*detJcbn(en,gs);           
                    delta_str(:,ii,gs)=delta_prm(1:2,indx,dd);
                    
                    Trac_prm_reverse=Trac_prm_new(1:2,indx,dd)*(1-Trac_prm_new(3,indx,dd))^b/(1-dam(dd))^b;
                    Trac_str(:,ii,gs)=Trac_prm_reverse; 
                    
                    F_m_str(:,ii,gs)=F_m_prm(:,indx2);
                    P_m_str(:,ii,gs)=P_m_prm(:,indx2);
                    
                    convergence_value=norm(prvStrain(1:2,1)-delta_str(:,ii,gs))+norm(prvStress(1:2,1)-Trac_str(:,ii,gs))+...
                        norm(prvStrain_m-F_m_str(:,ii,gs))+norm(prvStress_m-P_m_str(:,ii,gs));
                    if convergence_value>1e-8
                        num_of_unconverged_mps=num_of_unconverged_mps+1; 
                    end                   
                    %Force Vector for U problem           
                    barFu_str(numforu,1)= barFu_str(numforu,1)+Bm(:,1:2,en,gs)*Kref_int*delta_str(:,ii,gs)*glw(gs)*detJcbn(en,gs)+Bm_m(:,:,ii,gs)*K_mem*F_m_str(:,ii,gs)*glw(gs)*detJcbn(en,gs)-Bm_m(:,:,ii,gs)*K_mem*Bm_m(:,:,ii,gs)'*xy_m*glw(gs)*detJcbn(en,gs);       
                    %Force Vector for Lamu problem                
                    barFf_str(numforu,1)= barFf_str(numforu,1)+-1*Bm(:,1:2,en,gs)*Trac_str(:,ii,gs)*gw(gs)*detJcbn(en,gs)+-1*Bm_m(:,:,ii,gs)*P_m_str(:,ii,gs)*glw(gs)*detJcbn(en,gs);
                    
                    
                    value_nodes(loc,1)=value_nodes(loc,1)+dam_temp(en,gs)*gw(gs)*detJcbn(en,gs)/2;
                    weight_nodes(loc,1)=weight_nodes(loc,1)+gw(gs)*detJcbn(en,gs)/2;                   
                end
            end                      
        end
        
 %%
        % Post-processing
        disp(['Iteration: ' num2str(k) '    Tolerance: ' num2str(abs(Dis-prvDis)) ]);
        disp(['Iteration: ' num2str(k) '    num: ' num2str(num_of_unconverged_mps) ]);
        Iteration(k)=k;
        Tolerance(k)=abs(Dis-prvDis);
        % Check convergence
        if abs(Dis-prvDis) < tol
            Dstore(:,:,n)=D_temp(:,:);
            dam_c(:,:,n)=dam_temp(:,:);
            delta_store(:,:,:,n)=delta(:,:,:);
            Trac_store(:,:,:,n)=Trac(:,:,:);
            deltar_store(:,:,:,n)=delta_str(:,:,:);
            Tracr_store(:,:,:,n)=Trac_str(:,:,:);           
            break;
        else
            k = k + 1;
            prvDis = Dis;
        end
        if k==maxIter
            disp('迭代不收敛');
            Dstore(:,:,n)=D_temp(:,:);
            dam_c(:,:,n)=dam_temp(:,:);                        
            delta_store(:,:,:,n)=delta(:,:,:);
            Trac_store(:,:,:,n)=Trac(:,:,:);
        end
    end
    %%模型初始位置
     for i=1:tnn
        U_xy(i,1)=U(2*i-1,n);
        U_xy(i,2)=U(2*i,n);
    end
    xy_c(:,:)=xy(:,:)+U_xy(:,:);   
    disp(' ');
    [~,loc1]=ismember(V1,nitrt);
    [~,loc2]=ismember(V2,nitrt);
    [~,loc3]=ismember(V3,nitrt);
    [~,loc4]=ismember(V4,nitrt);
    [~,locl]=ismember(Left_nodes,nitrt);
    locl = setdiff(locl,union(loc1,loc4));
    [~,locb]=ismember(Bottom_nodes,nitrt);
    locb = setdiff(locb,union(loc1,loc2));
    [~,locr]=ismember(Right_nodes,nitrt);
    locr = setdiff(locr,union(loc2,loc3));
    [~,loct]=ismember(Top_nodes,nitrt);
    loct = setdiff(loct,union(loc3,loc4));
    x_old(1)=xy(loc1,1);y_old(1)=xy(loc1,2);
    x_old(2)=xy(loc2,1);y_old(2)=xy(loc2,2);
    x_old(3)=xy(loc3,1);y_old(3)=xy(loc3,2);
    x_old(4)=xy(loc4,1);y_old(4)=xy(loc4,2);
    x_old(5)=xy(loc1,1);y_old(5)=xy(loc1,2);
    %%界面位置
    k=0;
    for i=1:length(Ele_int)
        [~,eloc]=ismember(Ele_int(i),eitrt); 
        gnn=egnn(eloc,:);
        [~,nloc]=ismember(gnn,nitrt);
        k=k+1;
        n_int_bot(2*k-1)=nloc(1);
        n_int_bot(2*k)=nloc(2);
        n_int_top(2*k-1)=nloc(3);
        n_int_top(2*k)=nloc(4);
    end
    int_bot=unique(n_int_bot);
    int_top=unique(n_int_top);
    int_bot_coord=xy(int_bot,:);
    int_top_coord=xy(int_top,:);
    [BBOT,index1]=sortrows(int_bot_coord,2,'descend');
    [BTOP,index2]=sortrows(int_top_coord,2,'descend');
    for i=1:length(int_bot)
        x_int_bot(i)=xy_c(int_bot(index1(i)),1);y_int_bot(i)=xy_c(int_bot(index1(i)),2);
        x_int_top(i)=xy_c(int_top(index2(i)),1);y_int_top(i)=xy_c(int_top(index2(i)),2);
    end     

    % Plotting figure
    for i=1:tnn
        value_nodes(i,1)=value_nodes(i,1)/weight_nodes(i,1);
    end
    figure(1);
    for en=1:tne
        gnn = egnn(en,:);
        [tf,loc]=ismember(gnn,nitrt); 
        for j=1:nne
            x(j)=xy_c(loc(j),1);
            y(j)=xy_c(loc(j),2);            
            dam_dd(j)=value_nodes(loc(j),1);
            Ux_dd(j)=U(2*loc(j)-1,n);
        end
        fill(x,y,Ux_dd,'FaceColor','interp');
        hold on;
    end
    plot(x_old,y_old,'--k');
    hold on;
    plot(x_int_bot,y_int_bot,'-k',x_int_top,y_int_top,'-k');
    shading interp;
    colorbar;
%     caxis([0 1]);
    axis equal; axis tight;
    title('dam');
    drawnow; 
    hold off;
end
for i=1:length(tItrt)
    dn(i)=delta_store(2,1,1,i);
    Tn(i)=Trac_store(2,1,1,i);
    damage(i)=dam(Dstore(1,1,i));
    
    dnr(i)=deltar_store(2,1,1,i);
    Tnr(i)=Tracr_store(2,1,1,i);
    
end
figure(3);    
plot(dn, Tn, '-',dnr,Tnr,'*');    
xlabel('dn'), ylabel('Tn')
figure(4);    
plot(tItrt, damage, '-');    
xlabel('dn'), ylabel('dam')