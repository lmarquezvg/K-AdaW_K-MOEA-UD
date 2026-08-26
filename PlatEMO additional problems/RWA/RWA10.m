classdef RWA10 < PROBLEM
% <multi/many> <real>
% RWA10 (Water and oil repellent fabric development)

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
            obj.M        = 7;
            obj.D        = 3;
            obj.lower    = [10.0, 10.0, 150.0];
            obj.upper    = [50.0, 50.0, 170.0];
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            X1 = PopDec(:,1);
            X2 = PopDec(:,2);
            X3 = PopDec(:,3);

            WCA = -1331.04 + 1.99 .* X1 + 0.33 .* X2 + 17.12 .* X3 - 0.02 .* X1 .* X1...
			- 0.05 .* X3 .* X3 - 15.33;

            OCA = -4231.14 + 4.27 .* X1 + 1.50 .* X2 + 52.30 .* X3 - 0.04 .* X1 .* X2...
			- 0.04 .* X1 .* X1 - 0.16 .* X3 .* X3 - 29.33;

            AP = 1766.80 - 32.32 .* X1 - 24.56 .* X2 - 10.48 .* X3 + 0.24 .* X1 .* X3...
			+ 0.19 .* X2 .* X3 - 0.06 .* X1 .* X1 - 0.10 .* X2 .* X2 - 413.33;

            CRA = -2342.13 - 1.556 .* X1 + 0.77 .* X2 + 31.14 .* X3 + 0.03 .* X1 .* X1...
			- 0.10 .* X3 .* X3 - 73.33;

            Stiffness = 9.34 + 0.02 .* X1 - 0.03 .* X2 - 0.03 .* X3 - 0.001 .* X1 .* X2...
			+ 0.0009 .* X2 .* X2 + 0.22;

            Tear = 1954.71 + 14.246 .* X1 + 5.00 .* X2 - 4.30 .* X3 - 0.22 .* X1 .* X1...
			- 0.33 .* X2 .* X2 - 8413.33;

            Tensile = 828.16 + 3.55 .* X1 + 73.65 .* X2 + 10.80 .* X3 - 0.56 .* X2 .* X3...
			+ 0.20 .* X2 .* X2 - 2814.83;
            
            PopObj = [-WCA, -OCA, -AP, -CRA, Stiffness, -Tear, -Tensile];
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