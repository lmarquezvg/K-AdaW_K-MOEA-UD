classdef RWA2 < PROBLEM
% <multi/many> <real>
% RWA2 (Crash-worthiness design of vehicles)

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
            obj.lower    = ones(1,obj.D);
            obj.upper    = ones(1,obj.D)*3;
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            t1 = PopDec(:,1);
            t2 = PopDec(:,2);
            t3 = PopDec(:,3);
            t4 = PopDec(:,4);
            t5 = PopDec(:,5);

            Mass = 1640.2823 + 2.3573285 .* t1 + 2.3220035 .* t2 + 4.5688768 .* t3...
			+ 7.7213633 .* t4 + 4.4559504 .* t5;

            Ain = 6.5856 + 1.15 .* t1 - 1.0427 .* t2 + 0.9738 .* t3 + 0.8364 .* t4...
			- 0.3695 .* t1 .* t4 + 0.0861 .* t1 .* t5 + 0.3628 .* t2 .* t4...
			- 0.1106 .* t1 .* t1 - 0.3437 .* t3 .* t3 + 0.1764 .* t4 .* t4;

            Intrusion = -0.0551 + 0.0181 .* t1 + 0.1024 .* t2 + 0.0421 .* t3...
			- 0.0073 .* t1 .* t2 + 0.024 .* t2 .* t3 - 0.0118 .* t2 .* t4...
			- 0.0204 .* t3 .* t4 - 0.008 .* t3 .* t5 - 0.0241 .* t2 .* t2...
			+ 0.0109 .* t4 .* t4;
            
            PopObj = [Mass, Ain, Intrusion];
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