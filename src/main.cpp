#include <iostream>
#include <vector>
#include "vector_store.h"

using namespace std;

int main(){
    VectorStore db(3);

    db.insert(1, {1.0f, 2.0f, 3.0f});
    db.insert(2, {4.0f, 5.0f, 6.0f});
    db.insert(3, {7.0f, 8.0f, 9.0f});

    vector<float> query = {1.0f, 2.0f, 2.5f};

    cout<< "L2 Search Results: " << endl;
    auto results_l2 = db.search(query, 2, Metric::L2);

    for(const auto& result : results_l2){
        cout << "ID: " << result.id << ", Score: " << result.score << endl;
    }

    cout<< "Cosine Search Results: " << endl;
    auto results_cosine = db.search(query, 2, Metric::Cosine);

    for(const auto& result : results_cosine){
        cout << "ID: " << result.id << ", Score: " << result.score << endl;
    }
    
    return 0;
}