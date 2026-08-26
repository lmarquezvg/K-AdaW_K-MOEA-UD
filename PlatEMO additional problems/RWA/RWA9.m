classdef RWA9 < PROBLEM
% <multi/many> <real>
% RWA9 (Ultra-wideband antenna design)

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
            obj.M        = 5;
            obj.D        = 6;
            obj.lower    = [17.5, 17.5, 2.0, 2.0, 5.0, 5.0];
            obj.upper    = [22.5, 22.5, 3.0, 3.0, 7.0, 6.0];
            obj.encoding = ones(1,obj.D);
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            l1 = PopDec(:,1);
            w1 = PopDec(:,2);
            l2 = PopDec(:,3);
            w2 = PopDec(:,4);
            a1 = PopDec(:,5);
            b1 = PopDec(:,6);
            a2 = l1 .* w1 .* l2 .* w2;
            b2 = l1 .* w1 .* l2 .* a1;
            d2 = w1 .* w2 .* a1 .* b1;

            F1 = 502.94 - 27.18 .* ((w1 - 20.0) / 0.5) + 43.08 .* ((l1 - 20.0) / 2.5)...
			+ 47.75 .* (a1 - 6.0) + 32.25 .* ((b1 - 5.5) / 0.5)...
			+ 31.67 .* (a2 - 11.0)...
			- 36.19 .* ((w1 - 20.0) / 0.5) .* ((w2 - 2.5) / 0.5)...
			- 39.44 .* ((w1 - 20.0) / 0.5) .* (a1 - 6.0)...
			+ 57.45 .* (a1 - 6.0) .* ((b1 - 5.5) / 0.5);

            F2 = 130.53 + 45.97 .* ((l1 - 20.0) / 2.5) - 52.93 .* ((w1 - 20.0) / 0.5)...
			- 78.93 .* (a1 - 6.0) + 79.22 .* (a2 - 11.0)...
			+ 47.23 .* ((w1 - 20.0) / 0.5) .* (a1 - 6.0)...
			- 40.61 .* ((w1 - 20.0) / 0.5) .* (a2 - 11.0)...
			- 50.62 .* (a1 - 6.0) .* (a2 - 11.0);

            F3 = 203.16 - 42.75 .* ((w1 - 20.0) / 0.5) + 56.67 .* (a1 - 6.0)...
			+ 19.88 .* ((b1 - 5.5) / 0.5) - 12.89 .* (a2 - 11.0)...
			- 35.09 .* (a1 - 6.0) .* ((b1 - 5.5) / 0.5)...
			- 22.91 .* ((b1 - 5.5) / 0.5) .* (a2 - 11.0);

            F4 = 0.76 - 0.06 .* ((l1 - 20.0) / 2.5) + 0.03 .* ((l2 - 2.5) / 0.5)...
			+ 0.02 .* (a2 - 11.0) - 0.02 .* ((b2 - 6.5) / 0.5)...
			- 0.03 .* ((d2 - 12.0) / 0.5)...
			+ 0.03 .* ((l1 - 20.0) / 2.5) .* ((w1 - 20.0) / 0.5)...
			- 0.02 .* ((l1 - 20.0) / 2.5) .* ((l2 - 2.5) / 0.5)...
			+ 0.02 .* ((l1 - 20.0) / 2.5) .* ((b2 - 6.5) / 0.5);

            F5 = 1.08 - 0.12 .* ((l1 - 20.0) / 2.5) - 0.26 .* ((w1 - 20.0) / 0.5)...
			- 0.05 .* (a2 - 11.0) - 0.12 .* ((b2 - 6.5) / 0.5)...
			+ 0.08 .* (a1 - 6.0) .* ((b2 - 6.5) / 0.5)...
			+ 0.07 .* (a2 - 6.0) .* ((b2 - 5.5) / 0.5);
            
            PopObj = [F1, -F2, -F3, -F4, F5];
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