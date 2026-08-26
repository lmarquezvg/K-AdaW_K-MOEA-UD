classdef RWA1 < PROBLEM
% <multi/many> <real>
% RWA1 (Honeycomb heat sink)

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
            obj.M        = 2;
            obj.D        = 5;
            obj.lower    = [20.0, 6.0, 20.0, 0.0, 8000.0];
            obj.upper    = [60.0, 15.0, 40.0, 30.0, 25000.0];
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            H = PopDec(:,1);
            t = PopDec(:,2);
            Sy = PopDec(:,3);
            theta = PopDec(:,4);
            Re = PopDec(:,5);

            Nu = 89.027 + 0.300 .* H - 0.096 .* t - 1.124 .* Sy - 0.968 .* theta...
			+ 4.148 .* 10e-3 .* Re + 0.0464 .* H .* t - 0.0244 .* H .* Sy...
			+ 0.0159 .* H .* theta + 4.151 .* 10e-5 .* H .* Re + 0.1111 .* t .* Sy...
			- 4.121 .* 10e-5 .* Sy .* Re + 4.192 .* 10e-5 .* theta .* Re;

            f = 0.4753 - 0.0181 .* H + 0.0420 .* t + 5.481 .* 10e-3 .* Sy - 0.0191 .* theta...
			- 3.416 .* 10e-6 .* Re - 8.851 .* 10e-4 .* H .* Sy...
			+ 8.702 .* 10e-4 .* H .* theta + 1.536 .* 10e-3 .* t .* theta...
			- 2.761 .* 10e-6 .* t .* Re - 4.400 .* 10e-4 .* Sy .* theta...
			+ 9.714 .* 10e-7 .* Sy .* Re + 6.777 .* 10e-4 .* H .* H;

            PopObj = [-Nu, f];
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