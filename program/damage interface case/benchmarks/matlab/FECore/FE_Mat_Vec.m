%% Force Vectors for DD
%
% Author: Abdullah Waseem
% Created: 16-January-2020
% Contact: engineerabdullah@ymail.com

% Initialization
barFg_str = zeros(tnn,1);
barFj_str = zeros(tnn,1);
%% Force vector for U problem
barFu_str=zeros(2*tnn,1);
%% Force vector for Lamu Problem
barFf_str=zeros(2*tnn,1);

Ke_c = zeros(nne,nne,tne);
Me_c = zeros(nne,nne,tne);
Ke_m=zeros(2*nne,2*nne,tne);


% Element loop.
bs=0;%counting bulk element
bw=0;
ii=0;%counting interface element
for en = 1 : tne   
    % Calling the global node numbering
    gnn = egnn(en,:);
    [~,loc]=ismember(gnn,nitrt);
    numforu(1)=loc(1)*2-1;numforu(2)=loc(1)*2;
    numforu(3)=loc(2)*2-1;numforu(4)=loc(2)*2;
    numforu(5)=loc(3)*2-1;numforu(6)=loc(3)*2;
    numforu(7)=loc(4)*2-1;numforu(8)=loc(4)*2;              
    xy_m(1,1)=xy(loc(1),1);xy_m(2,1)=xy(loc(1),2);xy_m(3,1)=xy(loc(2),1);xy_m(4,1)=xy(loc(2),2);           
    xy_m(5,1)=xy(loc(3),1);xy_m(6,1)=xy(loc(3),2);xy_m(7,1)=xy(loc(4),1);xy_m(8,1)=xy(loc(4),2);   
    %strong bulk part
    if(ismember(eitrt(en),Ele_left))
        bs=bs+1;
        for gs = 1 : ngp       
        %Force Vector for U problem
            barFu_str(numforu,1)= barFu_str(numforu,1)+Bm(:,:,en,gs)*Kref_s*(P_s_str(:,bs,gs))*glw(gs)*detJcbn(en,gs)-Bm(:,:,en,gs)*Kref_s*Bm(:,:,en,gs)'*xy_m*glw(gs)*detJcbn(en,gs);
        %Force Vector for Lamu problem     
            barFf_str(numforu,1)= barFf_str(numforu,1)+-1*Bm(:,:,en,gs)*(P_s_str(:,bs,gs))*glw(gs)*detJcbn(en,gs);
        %Mechanical part:
            Ke_m(:,:,en)=Ke_m(:,:,en)+Bm(:,:,en,gs)*Kref_s*Bm(:,:,en,gs)'*glw(gs)*detJcbn(en,gs);
        end
    end
    %%weak bulk part
    if(ismember(eitrt(en),Ele_right))
        bw=bw+1;
        for gs = 1 : ngp       
        %Force Vector for U problem
            barFu_str(numforu,1)= barFu_str(numforu,1)+Bm(:,:,en,gs)*Kref_w*(P_w_str(:,bw,gs))*glw(gs)*detJcbn(en,gs)-Bm(:,:,en,gs)*Kref_w*Bm(:,:,en,gs)'*xy_m*glw(gs)*detJcbn(en,gs);
        %Force Vector for Lamu problem     
            barFf_str(numforu,1)= barFf_str(numforu,1)+-1*Bm(:,:,en,gs)*(P_w_str(:,bw,gs))*glw(gs)*detJcbn(en,gs);
        %Mechanical part:
            Ke_m(:,:,en)=Ke_m(:,:,en)+Bm(:,:,en,gs)*Kref_w*Bm(:,:,en,gs)'*glw(gs)*detJcbn(en,gs);
        end
    end    
    %for interface element
    if(ismember(eitrt(en),Ele_int))
        ii=ii+1;
        for gs = 1 : ngp_int      
        %Force Vector for U problem
            barFu_str(numforu,1)= barFu_str(numforu,1)+Bm(:,1:2,en,gs)*Kref_int*delta_str(:,ii,gs)*glw(gs)*detJcbn(en,gs)+Bm_m(:,:,ii,gs)*K_mem*F_m_str(:,ii,gs)*glw(gs)*detJcbn(en,gs)-Bm_m(:,:,ii,gs)*K_mem*Bm_m(:,:,ii,gs)'*xy_m*glw(gs)*detJcbn(en,gs);
        %Force Vector for Lamu problem     
            barFf_str(numforu,1)= barFf_str(numforu,1)+-1*Bm(:,1:2,en,gs)*Trac_str(:,ii,gs)*glw(gs)*detJcbn(en,gs)+-1*Bm_m(:,:,ii,gs)*P_m_str(:,ii,gs)*glw(gs)*detJcbn(en,gs);
        %Mechanical part
            Ke_m(:,:,en)=Ke_m(:,:,en)+Bm(:,1:2,en,gs)*Kref_int*Bm(:,1:2,en,gs)'*glw(gs)*detJcbn(en,gs)+Bm_m(:,:,ii,gs)*K_mem*Bm_m(:,:,ii,gs)'*glw(gs)*detJcbn(en,gs);
        end
    end
    % Integration loop

end

% Assembly
% barK_C = AssembleMatrix(egnn, nne, tne, Ke_c,nitrt);
[barK_M,barK_ss] = AssembleMatrix(egnn, 2*nne, tne, Ke_m,nitrt);
% barM = AssembleMatrix(egnn, nne, tne, Me_c,nitrt);