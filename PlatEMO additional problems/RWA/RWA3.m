classdef RWA3 < PROBLEM
% <multi/many> <real>
% RWA3 (Synthesis gas production)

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
            obj.D        = 3;
            obj.lower    = [0.25, 10000.0, 600.0];
            obj.upper    = [0.55, 20000.0, 1100.0];
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            O2CH4 = PopDec(:,1);
            GV = PopDec(:,2);
            T = PopDec(:,3);

            HC4_conversion = (-8.87e-6)...
			.* (86.74 + 14.6 .* O2CH4 - 3.06 .* GV + 18.82 .* T + 3.14 .* O2CH4 .* GV...
					- 6.91 .* O2CH4 .* O2CH4 - 13.31 .* T .* T);
            
            CO_selectivity = (-2.152e-9)...
			.* (39.46 + 5.98 .* O2CH4 - 2.4 .* GV + 13.06 .* T + 2.5 .* O2CH4 .* GV...
					+ 1.64 .* GV .* T - 3.9 .* O2CH4 .* O2CH4 - 10.15 .* T .* T...
					- 3.69 .* GV .* GV .* O2CH4) + 45.7;
            
            H2_CO_ratio =...
			(4.425e-10)...
					.* (1.29 - 0.45 .* T - 0.112 .* O2CH4 .* GV - 0.142 .* T .* GV...
							+ 0.109 .* O2CH4 .* O2CH4 + 0.405 .* T .* T...
							+ 0.167 .* T .* T .* GV) + 0.18;

            PopObj = [-HC4_conversion, -CO_selectivity, H2_CO_ratio];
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