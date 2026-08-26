classdef RWA4 < PROBLEM
% <multi/many> <real>
% RWA4 (Wire electrical discharge machining)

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
            obj.D        = 5;
            obj.lower    = [1.0, 10.0, 850.0, 20.0, 4.0];
            obj.upper    = [1.4, 26.0, 1650.0, 40.0, 8.0];
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            x1 = PopDec(:,1);
            x2 = PopDec(:,2);
            x3 = PopDec(:,3);
            x4 = PopDec(:,4);
            x5 = PopDec(:,5);

            CR = 1.74 + 0.42 .* x1 - 0.27 .* x2 + 0.087 .* x3 - 0.19 .* x4 + 0.18 .* x5...
			+ 0.11 .* x1 .* x1 + 0.036 .* x4 .* x4 - 0.025 .* x5 .* x5...
			+ 0.044 .* x1 .* x2 + 0.034 .* x1 .* x4 + 0.17 .* x1 .* x5...
			- 0.028 .* x2 .* x4 + 0.093 .* x3 .* x4 - 0.033 .* x4 .* x5;

            Ra = 2.19 + 0.26 .* x1 - 0.088 .* x2 + 0.037 .* x3 - 0.16 .* x4 + 0.069 .* x5...
			+ 0.036 .* x1 .* x1 + 0.11 .* x1 .* x3 - 0.077 .* x1 .* x4...
			- 0.075 .* x2 .* x3 + 0.054 .* x2 .* x4 + 0.090 .* x3 .* x5...
			+ 0.041 .* x4 .* x5;

            DD = 0.095 + 0.013 .* x1 - 8.625 .* 1e-003 .* x2 - 5.458 .* 1e-003 .* x3...
			- 0.012 .* x4 + 1.462 .* 1e-003 .* x1 .* x1 - 6.635 .* 1e-004 .* x2 .* x2...
			- 1.788 .* 1e-003 .* x4 .* x4 - 0.011 .* x1 .* x2...
			- 6.188 .* 1e-003 .* x1 .* x3 + 8.937 .* 1e-003 .* x1 .* x4...
			- 4.563 .* 1e-003 .* x1 .* x5 - 0.012 .* x2 .* x3...
			- 1.063 .* 1e-003 .* x2 .* x4 + 2.438 .* 1e-003 .* x2 .* x5...
			- 1.937 .* 1e-003 .* x3 .* x4 - 1.188 .* 1e-003 .* x3 .* x5...
			- 3.312 .* 1e-003 .* x4 .* x5;
            
            PopObj = [-CR, Ra, DD];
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