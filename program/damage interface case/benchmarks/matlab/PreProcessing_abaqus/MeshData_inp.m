%% Reading .inp file
%%sc=1;
%%filename='Square_interface';
msh = inpReader([filename '.inp']);


% Extracting mesh data from the output. 
dim = 2;                        % Dimensionality of the Problem

%% Node Data
%%tag：1-左下角；2-右下角；3-右上角；4-左上角；5-左边节点；6-下边节点；7-右边节点；8-上边节点；
tnn   = msh.nbNod;                 % Total number of nodes
nnsets=length(msh.nsets(:,1));
nitrt = msh.NOD_Tag;                   % Node iterator
xy    = msh.POS(:, 1 : dim);       % Nodal coordinates
xy    = xy * sc;                   % Scale changing
V     = sc*sc;

%% Element Data
%%tag:1-左侧单元集合；2-界面单元集合；3-右边单元集合
eitrt         = msh.ELE_Tag;             % Element Iterator
tne           = msh.nbElm;                                          % Total number of elements
nne           = length(msh.ELE_NODES(1,:));              % Number of nodes in an elements.
egnn          = msh.ELE_NODES;                          % Element global node numbering
lnn           = 1 : nne;                                                % Local node numbering

k1=0;k2=0;k3=0;
for i=1:tne
    if (msh.elsets(i,1)==1)
        k1=k1+1;
        Ele_left(k1)=msh.elsets(i,2);
    end
    if (msh.elsets(i,1)==2)
        k2=k2+1;
        Ele_int(k2)=msh.elsets(i,2);
    end
    if (msh.elsets(i,1)==3)
        k3=k3+1;
        Ele_right(k3)=msh.elsets(i,2);
    end    
end


%% Boundary Data
%%tag：1-左下角；2-右下角；3-右上角；4-左上角；5-左边节点；6-下边节点；7-右边节点；8-上边节点；
n1=0;n2=0;n3=0;n4=0;n5=0;n6=0;n7=0;n8=0;

for i=1:nnsets
    if (msh.nsets(i,1)==1)
        n1=n1+1;
        V1(n1)=msh.nsets(i,2);
    end
    if (msh.nsets(i,1)==2)
        n2=n2+1;
        V2(n2)=msh.nsets(i,2);
    end
    if (msh.nsets(i,1)==3)
        n3=n3+1;
        V3(n3)=msh.nsets(i,2);
    end
    if (msh.nsets(i,1)==4)
        n4=n4+1;
        V4(n4)=msh.nsets(i,2);
    end
     if (msh.nsets(i,1)==5)
        n5=n5+1;
        Left_nodes(n5)=msh.nsets(i,2);
     end 
      if (msh.nsets(i,1)==6)
        n6=n6+1;
        Bottom_nodes(n6)=msh.nsets(i,2);
      end 
      if (msh.nsets(i,1)==7)
        n7=n7+1;
        Right_nodes(n7)=msh.nsets(i,2);
      end 
      if (msh.nsets(i,1)==8)
        n8=n8+1;
        Top_nodes(n8)=msh.nsets(i,2);
     end     
end

clear msh

%% Plotting the mesh.
% Uncomment if needed.
% figure(1)
% pdeplot(xy(:,1:2)',[],[egnn ones(size(egnn,1),1)]','Mesh','on');
% axis tight

%% 
disp(' ')
disp(['Number of Elements : ' num2str(tne)]);
disp(['Number of Nodes    : ' num2str(tnn)]);
disp(' ')



