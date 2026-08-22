function [ barK,barK_new ] = AssembleMatrix( egnn, nne, tne, eK,nitrt)
% This function assembles the FEM matrix
% 
% Author:           Lizhenhui Zhou      
% Length of the C,R and V columns   len = (#nodes in X) x (#nodes in Y) x tne
len = nne * nne * tne;
% Initializing the location and storage vectors.
Ridx = zeros(len,1);
Cidx = zeros(len,1);
VK = zeros(len, 1);
% Indexer
idx = 1;
barK=zeros((nne/4)*length(nitrt),(nne/4)*length(nitrt));
% Loop over all the elements
for en = 1 : tne
    % Calling the global nodes in that element
    gn = egnn(en, :);
    [~,loc]=ismember(gn,nitrt);
    % Loop over the element nodes
    if (nne==4)
        for I = 1 : nne
            for J = 1 : nne
            % Storing
                barK(loc(I),loc(J))=barK(loc(I),loc(J))+eK(I,J,en);
            end
        end        
    end
    if (nne==8)
        numforu(1)=loc(1)*2-1;numforu(2)=loc(1)*2;
        numforu(3)=loc(2)*2-1;numforu(4)=loc(2)*2;
        numforu(5)=loc(3)*2-1;numforu(6)=loc(3)*2;
        numforu(7)=loc(4)*2-1;numforu(8)=loc(4)*2;           
        for I = 1 : nne
            for J = 1 : nne
            % Storing
                barK(numforu(I),numforu(J))=barK(numforu(I),numforu(J))+eK(I,J,en);
                Ridx(idx,1) = numforu(I);
                Cidx(idx,1) = numforu(J);
                VK(idx,1)   = eK(I,J,en);
                idx = idx + 1;                
            end
        end   
    end
end
barK_new = sparse(Ridx, Cidx, VK);
end
