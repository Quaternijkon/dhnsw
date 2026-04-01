import re

with open('hnswlib/visited_list_pool.h', 'r') as f:
    text = f.read()

target = """    VisitedList *getFreeVisitedList() {
        VisitedList *rez;
        {
            std::unique_lock <std::mutex> lock(poolguard);
            if (pool.size() > 0) {
                rez = pool.front();
                pool.pop_front();
            } else {
                rez = new VisitedList(numelements);
            }
        }
        rez->reset();
        return rez;
    }

    void releaseVisitedList(VisitedList *vl) {
        std::unique_lock <std::mutex> lock(poolguard);
        pool.push_front(vl);
    }"""

rep = """    VisitedList *getFreeVisitedList() {
        thread_local VisitedList* local_vl = nullptr;
        if (!local_vl) {
            local_vl = new VisitedList(numelements);
        }
        local_vl->reset();
        return local_vl;
    }

    void releaseVisitedList(VisitedList *vl) {
        // Do nothing, thread_local manages it
    }"""

text = text.replace(target, rep)
with open('hnswlib/visited_list_pool.h', 'w') as f:
    f.write(text)

