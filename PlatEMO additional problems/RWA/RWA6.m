classdef RWA6 < PROBLEM
% <multi/many> <real>
% RWA6 (Milling parameters for ultrahigh-strength steel)

%------------------------------- Reference --------------------------------
% S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez,
% "Engineering applications of multi-objective evolutionary algorithms: A
% test suite of box-constrained real-world problems", in Engineering
% Applications of Artificial Intelligence, vol. 123, part A, 106192, 2023.
%------------------------------- Copyright --------------------------------
% Copyright (c) 2023 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    methods
        %% Default settings of the problem
        function Setting(obj)
            obj.M        = 3;
            obj.D        = 4;
            obj.lower    = [12.56, 0.02, 1.0, 0.5];
            obj.upper    = [25.12, 0.06, 5.0, 2.0];
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            vc = PopDec(:,1);
            fz = PopDec(:,2);
            ap = PopDec(:,3);
            ae = PopDec(:,4);
            d = 2.5;
            z = 1.0;

            Ft = -54.3 - 1.18 .* vc - 2429 .* fz + 104.2 .* ap + 129.0 .* ae...
			- 18.9 .* vc .* fz - 0.209 .* vc .* ap - 0.673 .* vc .* ae + 265 .* fz .* ap...
			+ 1209 .* fz .* ae + 22.76 .* ap .* ae + 0.066 .* vc .* vc...
			+ 32117 .* fz .* fz - 16.98 .* ap .* ap - 47.6 .* ae .* ae;

            Ra = 0.227 - 0.0072 .* vc + 1.89 .* fz - 0.0203 .* ap + 0.3075 .* ae...
			- 0.198 .* vc .* fz - 0.000955 .* vc .* ap - 0.00656 .* vc .* ae...
			+ 0.209 .* fz .* ap + 0.783 .* fz .* ae + 0.02275 .* ap .* ae...
			+ 0.000355 .* vc .* vc + 35 .* fz .* fz + 0.00037 .* ap .* ap...
			- 0.0791 .* ae .* ae;

            MRR = (1000.0 .* vc .* fz .* z .* ap .* ae) / (pi .* d);
            
            PopObj = [Ft, Ra, -MRR];
        end
        %% Generate points on the Pareto front
        function R = GetOptimum(obj,N)
            R = [];
        end
        %% Generate the image of Pareto front
        function R = GetPF(obj)
            R = [];
        end
    end
end