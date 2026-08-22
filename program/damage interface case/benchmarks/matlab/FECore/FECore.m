%% Precalculation and storage of element data. 
%
% Author: Abdullah Waseem       
% Created: 19-August-2017       
% Contact: engineerabdullah@ymail.com
% 
% In a normal FE calculations it should be performed at each gauss point
% here it is done to gain speeds during post-processing.

% Initializing
Jcbn    = zeros(dim,dim,tne,ngp);
Bc      = zeros(nne,dim,tne,ngp);
Bm      = zeros(nne*2,dim+2,tne,ngp);%%8x4 matrix
Bm_m    = zeros(nne*2,dim+2,tnei,ngp_int);%%8x4 matrix ±¡Ä¤×ª»»¾ØÕó
detJcbn = zeros(tne,ngp);
I_ebar=zeros(2,2,tnei,ngp_int);
mat_gtol=zeros(4,4,tnei,ngp_int);

k=0;
% Element loop.
for en = 1 : tne
    % Integration loop
    if(ismember(eitrt(en),Ele_left)||ismember(eitrt(en),Ele_right))
        for gs = 1 : ngp
        % Jacobian Matrix
            [tf,loc]=ismember(egnn(en,:),nitrt);
            Jcbn(:,:,en,gs) = xy(loc,:)' * DPHI(:,:,gs);		
        % Its determinant "the differential area"
            detJcbn(en,gs)  = det(Jcbn(:,:,en,gs))/Ad;		
        % Strain Gradient Be				  % This is the inv(Jcbn) 
            Bc(:,:,en,gs)   = DPHI(:,:,gs) * (Jcbn(:,:,en,gs)\eye(dim,dim)); 
            Bm(1,1,en,gs)=Bc(1,1,en,gs);Bm(3,1,en,gs)=Bc(2,1,en,gs);Bm(5,1,en,gs)=Bc(3,1,en,gs);Bm(7,1,en,gs)=Bc(4,1,en,gs);
            Bm(1,2,en,gs)=Bc(1,2,en,gs);Bm(3,2,en,gs)=Bc(2,2,en,gs);Bm(5,2,en,gs)=Bc(3,2,en,gs);Bm(7,2,en,gs)=Bc(4,2,en,gs);
            Bm(2,3,en,gs)=Bc(1,1,en,gs);Bm(4,3,en,gs)=Bc(2,1,en,gs);Bm(6,3,en,gs)=Bc(3,1,en,gs);Bm(8,3,en,gs)=Bc(4,1,en,gs);
            Bm(2,4,en,gs)=Bc(1,2,en,gs);Bm(4,4,en,gs)=Bc(2,2,en,gs);Bm(6,4,en,gs)=Bc(3,2,en,gs);Bm(8,4,en,gs)=Bc(4,2,en,gs);
        end        
    end
    if(ismember(eitrt(en),Ele_int))
        k=k+1;
        for gs=1:ngp_int
            [tf,loc]=ismember(egnn(en,:),nitrt);           
            N1_der=-0.5;
            N2_der=0.5;
            Rm=zeros(4,8);
            Rm(1,1)=1-alpha_m;Rm(1,7)=alpha_m;
            Rm(2,2)=1-alpha_m;Rm(2,8)=alpha_m;
            Rm(3,3)=1-alpha_m;Rm(3,5)=alpha_m;
            Rm(4,4)=1-alpha_m;Rm(4,6)=alpha_m;
            xy_m(1,1)=xy(loc(1),1);xy_m(2,1)=xy(loc(1),2);xy_m(3,1)=xy(loc(2),1);xy_m(4,1)=xy(loc(2),2);
            xy_m(5,1)=xy(loc(3),1);xy_m(6,1)=xy(loc(3),2);xy_m(7,1)=xy(loc(4),1);xy_m(8,1)=xy(loc(4),2);
            dN_der=[-0.5;0.5];
            dXdeta=[-0.5 0 0.5 0;0 -0.5 0 0.5]*Rm*xy_m;
            aa1=dXdeta(1);aa2=dXdeta(2);
            detadX=[aa1/(aa1^2+aa2^2) aa2/(aa1^2+aa2^2)];
            dNdX=dN_der*detadX;
            dNebardXebar=zeros(4,4);
            dNebardXebar(1,1)=dNdX(1,1);dNebardXebar(1,3)=dNdX(2,1);
            dNebardXebar(2,1)=dNdX(1,2);dNebardXebar(2,3)=dNdX(2,2);
            dNebardXebar(3,2)=dNdX(1,1);dNebardXebar(3,4)=dNdX(2,1);
            dNebardXebar(4,2)=dNdX(1,2);dNebardXebar(4,4)=dNdX(2,2);
            d_N_1=((1-alpha_m)*xy(loc(1),1)+alpha_m*xy(loc(4),1));
            d_N_2=((1-alpha_m)*xy(loc(1),2)+alpha_m*xy(loc(4),2));
            d_N_3=((1-alpha_m)*xy(loc(2),1)+alpha_m*xy(loc(3),1));
            d_N_4=((1-alpha_m)*xy(loc(2),2)+alpha_m*xy(loc(3),2));
            d_x=d_N_3-d_N_1;
            d_y=d_N_4-d_N_2;
            el_length=(d_x^2+d_y^2)^0.5;
            cos_a=d_x/el_length;
            sin_a=d_y/el_length;
            R(1,1)=cos_a;R(1,2)=sin_a;R(2,1)=-sin_a;R(2,2)=cos_a;
            RR=zeros(8,8);
            I_ebar(1,1,k,gs)=cos_a^2;I_ebar(1,2,k,gs)=sin_a*cos_a;I_ebar(2,1,k,gs)=sin_a*cos_a;I_ebar(2,2,k,gs)=sin_a^2;
            I_loc=zeros(4,4);
            I_loc(1,1)=I_ebar(1,1,k,gs);I_loc(1,3)=I_ebar(1,2,k,gs);
            I_loc(2,2)=I_ebar(1,1,k,gs);I_loc(2,4)=I_ebar(1,2,k,gs);
            I_loc(3,1)=I_ebar(2,1,k,gs);I_loc(3,3)=I_ebar(2,2,k,gs);
            I_loc(4,2)=I_ebar(2,1,k,gs);I_loc(4,4)=I_ebar(2,2,k,gs);
            for i=1:nne
                RR(2*(i-1)+1,2*(i-1)+1)=R(1,1);
                RR(2*(i-1)+1,2*(i-1)+2)=R(1,2);
                RR(2*(i-1)+2,2*(i-1)+1)=R(2,1);
                RR(2*(i-1)+2,2*(i-1)+2)=R(2,2);
            end
            d_mid_x=N1_der*d_N_1+N2_der*d_N_3;
            d_mid_y=N1_der*d_N_2+N2_der*d_N_4;
            detJcbn(en,gs)=(d_mid_x^2+d_mid_y^2)^0.5;
            Bc(1,1,en,gs)=DPHI_int(1,gs);
            Bc(2,1,en,gs)=DPHI_int(2,gs);
            Bc(3,1,en,gs)=DPHI_int(3,gs);
            Bc(4,1,en,gs)=DPHI_int(4,gs);
            tt=NN(:,:,gs)*LL(:,:)*RR(:,:);
            tt=tt';
            Bm(:,1:2,en,gs)=tt;
            mat_gtol(1,1,k,gs)=cos_a^2;mat_gtol(1,2,k,gs)=cos_a*sin_a;mat_gtol(1,3,k,gs)=cos_a*sin_a;mat_gtol(1,4,k,gs)=sin_a^2;
            mat_gtol(2,1,k,gs)=-sin_a*cos_a;mat_gtol(2,2,k,gs)=cos_a^2;mat_gtol(2,3,k,gs)=-1*sin_a^2;mat_gtol(2,4,k,gs)=cos_a*sin_a;
            mat_gtol(3,1,k,gs)=-sin_a*cos_a;mat_gtol(3,2,k,gs)=-1*sin_a^2;mat_gtol(3,3,k,gs)=cos_a^2;mat_gtol(3,4,k,gs)=cos_a*sin_a;
            mat_gtol(4,1,k,gs)=sin_a^2;mat_gtol(4,2,k,gs)=-1*cos_a*sin_a;mat_gtol(4,3,k,gs)=-1*cos_a*sin_a;mat_gtol(4,4,k,gs)=cos_a^2;
            tt2=mat_gtol(:,:,k,gs)*dNebardXebar*Rm;
            Bm_m(:,:,k,gs)=tt2';            
        end
    end
end
