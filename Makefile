CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -Icpp/include

ifeq ($(OS),Windows_NT)
	TARGET = bin/ugo_engine.exe
	MKDIR = if not exist bin mkdir bin
else
	TARGET = bin/ugo_engine
	MKDIR = mkdir -p bin
endif

all: $(TARGET)

$(TARGET): cpp/src/main.cpp cpp/include/graph.hpp cpp/include/algorithms.hpp
	$(MKDIR)
	$(CXX) $(CXXFLAGS) cpp/src/main.cpp -o $(TARGET)

run: $(TARGET)
	$(TARGET) --k 8 --max-k 15 --bench-runs 200

clean:
	rm -rf bin
