# Quantum Computing and Quantum Machine Learning 

The first part of the course (project 1 and till mid march) has its
focus on studies of quantum-mechanical many-particle systems using
quantum computing algorithms and quantum computers. The second part
depends on the interests and backgrounds of the
participants. The lectures cover mainly quantum machine learning
algorithms with an emphasis on variational quantum algorithms for
NISQ-era quantum computers.  The schedule is adaptive and the lecture
plan for the spring 2027 (see below) follows the plan from the spring
2026 and reflects the choices which can be made.

During the spring semester of 2026 we have discussed for example quantum machine learning methods such as
quantum neural networks, quantum support vector machines, quantum Boltzmann
machines and the QAOA algorithm. Fault-tolerant algorithms like
quantum Fourier transforms, quantum phase estimation and the HHL
algorithm are also discussed. This is also a possibility during spring 2027.

###  Lecture notes
- Book 1, first half on _Quantum Computing_ at https://github.com/CompPhysics/QuantumComputingMachineLearning/blob/gh-pages/doc/LectureBooks/Part1/Book1/Book1.pdf and  see https://github.com/CompPhysics/QuantumComputingMachineLearning/blob/gh-pages/doc/LectureBooks/Part1/JupyterBook/_build/html/index.html for the companion jupyter-book
- Book 2, second half of semester on _Quantum Machine Learning_ at https://github.com/CompPhysics/QuantumComputingMachineLearning/blob/gh-pages/doc/LectureBooks/Part2/Book2/QMLBook.pdf and  see https://github.com/CompPhysics/QuantumComputingMachineLearning/blob/gh-pages/doc/LectureBooks/Part2/JupyterBook/_build/html/index.html for the companion jupyter-book

### Other textbooks used:
- Maria Schuld and Francesco Petruccione, Machine Learning with Quantum Computers, see https://link.springer.com/book/10.1007/978-3-030-83098-4
- Wolfgang Scherer, Mathematics of Quantum Computing, see https://link.springer.com/book/10.1007/978-3-030-12358-1
- Hidary, Quantum Computing: An Applied Approach, see https://link.springer.com/book/10.1007/978-3-030-23922-0
- Robert Hundt, Quantum Computing for Programmers, https://www.cambridge.org/core/books/quantum-computing-for-programmers/BA1C887BE4AC0D0D5653E71FFBEF61C6
- Claudio Conti, Quantum Machine Learning (Springer), https://link.springer.com/book/10.1007/978-3-031-44226-1
- Robert Loredo, Learn Quantum Computing with Python and IBM Quantum Experience, see https://github.com/PacktPublishing/Learn-Quantum-Computing-with-Python-and-IBM-Quantum-Experience
- Stefano Olivares, A Student’s Guide to Quantum Computing, see https://link.springer.com/book/10.1007/978-3-031-83361-8

### Interesting online courses and software:
- IBM's Quantum Computer Programming: Hands-On Workshop at https://quantgates.com/learn-quantum
- QuTip at https://github.com/qutip and https://qutip.org/
- QisKit at https://www.ibm.com/quantum/qiskit
- PySCF for traditional quantum mechanical methods at https://pyscf.org/user/install.html#how-to-install-pyscf. This library can be integrated with QisKit for quantum computing simulations.
- Qbraid at https://www.qbraid.com
- PennyLane at https://pennylane.ai/ (tailored to machine learning)

### Time: Lectures each Thursday at 1015am-12pm CET and exercise sessions Thursdays at 1215pm-2pm CET (The lecture sessions will be recorded)
-Permanent Zoom link for the whole semester is https://uio.zoom.us/my/mortenhj

## Week 1, Thursday January 21, 2027. Overview of first week, Basic Notions of Quantum Mechanics
- Definitions, Linear Algebra reminder, Hilbert Space, Operators on Hilbert Spaces, Composite Systems
  - Definitions
  - Mathematical notation, Hilbert spaces and operators
  - Description of Quantum Systems and one-qubit systems 
  - States in Hilbert Space, pure and mixed states
  - _Reading recommendation_: Scherer chapter 2 and/or Hidary chapter 12

## Week 2, Thursday January 28, 2027. Composite Systems and Tensor Products
  - Spectral decomposition and measurements
  - Density matrices
  - Entanglement, pure and mixed states
  - _Reading recommendation_: Scherer chapter 2 and sections 3.1-3.3. Hundt, Quantum Computing for Programmers, chapter 2.1-2.5. Hundt's text is relevant for the programming part where we build from scratch the ingredients we will need.

## Week 3, Thursday February 4, 2027. Density matrices and Measurements
  - Density matrices, entanglement and entropies

## Week 4, Thursday February 11, 2027. Entanglement and entropies
  - Reminder from last week on entanglement, density matrices and entropies
  - One-qubit and two-qubit gates, background and realizations
  - Simple Hamiltonian systems and getting started with the first project
  - _Reading recommendation_: For the discussion of one-qubit, two-qubit and other gates, sections 2.6-2.11 and 3.1-3.4 of Hundt's book Quantum Computing for Programmers, contain most of the relevant information.
  
## Week 5, Thursday February 18, 2027. Getting started with the VQE algorithm
  - Quantum gates and operations and simple quantum algorithms
  - Discussion of the VQE algorithm and discussions of project 1
  - Simple one-qubit and two-qubit Hamiltonians
  - _Reading recommendation_: For the discussion of one-qubit, two-qubit and other gates, sections 2.6-2.11, 3.1-3.4 and 6.11.1-.6.11.3 of Hundt's book Quantum Computing for Programmers, contain most of the relevant information.

## Week 6, Thursday February 25, 2027. Implementing the VQE with measurements and evaluation of gradients
  - VQE and adaptive VQE, Variational Quantum Eigensolver and discussion of codes
  - Simulations of  of Hamiltonians, focus on the one- and two-qubit Hamiltonians
  - Start discussions of Lipkin model

## Week 7, Thursday March 4, 2027. VQE for two-qubit systems and the Lipkin model
  - Implementing the VQE algorithm for the two-qubit and Lipkin-model Hamiltonians.

## Week 8, Thursday March 11, 2027. Solving quantum mechanical problems
  - Lipkin model and VQE
  - Jordan-Wigner transformation and other Hamiltonians as examples
  - Start discussion of Quantum Fourier Transforms
  - Lab/exercise session: work on project 1

## Week 9, Thursday March 18, 2027. Discussions of project 1 and start discussion of Quantum Fourier transforms
  - Quantum Fourier transforms
  - Lab/exercise session: Discussion of project 1 and work on finalizing project 1

## Thursday March 25, 2027. Maundy Thursday (Easter break), public holiday in Norway, no classes

## Week 10, Thursday April 1, 2027
  - Quantum Fourier Transforms, algorithm and implementation
  - Quantum phase estimation (QPE) algorithm
  - Setting up circuits for QFTs and the QPE  and discussion of codes

## Week 11, Thursday April 8, 2027
  - Finalizing the QPE discussions, with codes and formalism
  - The HHL algorithm for solving linear algebra problems

## Week 12, Thursday April 15, 2027
  - The HHL algorithm, codes and algorithms

## Week 13, Thursday April 22, 2027. Quantum Machine Learning
  - QAOA algorithm and implementation

## Week 14, Thursday April 29, 2027. Quantum machine learning
  - Basics of quantum machine learning (QML) 
  - Quantum neural networks (QNN) and links to QAOA and other methods
  
## Thursday May 6, 2027. Ascension Day, public holiday in Norway, no classes

## Week 15, Thursday May 13, 2027. Quantum Machine Learning
  - Quantum neural networks and Quantum Physics Informed Neural Networks (QPINNs)
  - Solving differential equations with QPINNs

## Week 16, Thursday May 20, 2027
  - Quantum neural networks and quantum Boltzmann machines
  

## Week 17, Thursday May 27, 2027
  - Quantum Boltzmann machines (continued from previous week) and summary of course and discussion of and work on project 2
