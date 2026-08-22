function msh = inpReader(filename, which)
fid=fopen(filename,'r');
nbnsets=0;
nbesets=0;
while feof(fid)~=1
    gline=fgetl(fid);
%%read nodes
    if strcmp(gline,'*Node')
        msh.nbNod=0;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            msh.nbNod=msh.nbNod+1;
            aux(msh.nbNod,:)=str2num(tline); 
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);
        msh.POS=aux(:,2:3);
        msh.NOD_Tag=aux(:,1);
        numids=max(aux(:,1));
        IDS = zeros(1, numids);
        IDS(aux(:,1)) = 1:msh.nbNod;
        msh.MAX = max(msh.POS);
        msh.MIN = min(msh.POS);
    end
%%read elements
    if strcmp (gline,'*Element')
        msh.nbElm=0;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            msh.nbElm=msh.nbElm+1;
            bux(msh.nbElm,:)=str2num(tline);
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);      
%%二维四节点单元
        msh.ELE_NODES=bux(:,2:5);
        msh.ELE_Tag=bux(:,1);%%单元序号
    end
%%提取目标节点集合
%%tag：1-左下角；2-右下角；3-右上角；4-左上角；5-左边节点；6-下边节点；7-右边节点；8-上边节点；
%%左下角节点
    if strcmp(gline,'*Nset, nset=V1')
        tag=1;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%右下角节点
    if strcmp(gline,'*Nset, nset=V2')
        tag=2;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%右上角节点
    if strcmp(gline,'*Nset, nset=V3')
        tag=3;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%左上角节点
    if strcmp(gline,'*Nset, nset=V4')
        tag=4;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%左边节点
    if strcmp(gline,'*Nset, nset=Left')
        tag=5;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
    if strcmp(gline,'*Nset, nset=Left, generate')
        tag=5;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%下边节点
    if strcmp(gline,'*Nset, nset=Bottom')
        tag=6;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
    if strcmp(gline,'*Nset, nset=Bottom, generate')
        tag=6;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%右边节点
    if strcmp(gline,'*Nset, nset=Right')
        tag=7;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
    if strcmp(gline,'*Nset, nset=Right, generate')
        tag=7;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
%%上边节点
    if strcmp(gline,'*Nset, nset=Top')
        tag=8;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0); 
    end
    if strcmp(gline,'*Nset, nset=Top, generate')
        tag=8;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbnsets=nbnsets+1;
                msh.nsets(nbnsets,1)=tag;
                msh.nsets(nbnsets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);        
    end
%%提取单元集合
%%tag:1-左侧单元集合；2-界面单元集合；3-右边单元集合
%%左侧单元
    if strcmp(gline,'*Elset, elset=Bulk_left')
        tag=1;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbesets=nbesets+1;
                msh.elsets(nbesets,1)=tag;
                msh.elsets(nbesets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);        
    end
    if strcmp(gline,'*Elset, elset=Bulk_left, generate')
        tag=1;
        tline=fgetl(fid);
        while ischar(tline) && ~isempty(str2num(tline))
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbesets=nbesets+1;
                msh.elsets(nbesets,1)=tag;
                msh.elsets(nbesets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);        
    end
%%界面单元
    if strcmp(gline,'*Elset, elset=interface')
        tag=2;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbesets=nbesets+1;
                msh.elsets(nbesets,1)=tag;
                msh.elsets(nbesets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);        
    end
    if strcmp(gline,'*Elset, elset=interface, generate')
        tag=2;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbesets=nbesets+1;
                msh.elsets(nbesets,1)=tag;
                msh.elsets(nbesets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);        
    end
%%右侧单元
    if strcmp(gline,'*Elset, elset=Bulk_right')
        tag=3;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=1:length(ee)
                nbesets=nbesets+1;
                msh.elsets(nbesets,1)=tag;
                msh.elsets(nbesets,2)=ee(i);
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);
    end
    if strcmp(gline,'*Elset, elset=Bulk_right, generate')
        tag=3;
        tline=fgetl(fid);
        while isempty(str2num(tline))~=1
            ee=str2num(tline);
            for i=ee(1):ee(3):ee(2)
                nbesets=nbesets+1;
                msh.elsets(nbesets,1)=tag;
                msh.elsets(nbesets,2)=i;
            end
            tline=fgetl(fid);
        end
        fseek(fid,-1*(numel(tline)+2),0);
    end
end
fclose(fid);
return;

