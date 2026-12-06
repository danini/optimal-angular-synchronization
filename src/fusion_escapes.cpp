// SPDX-License-Identifier: MIT
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "optrot1d/primal_fusion.h"
#include <cstdint>
#include <tuple>

namespace py = pybind11;
namespace {
using I = std::int64_t;
using Array = py::array_t<I, py::array::c_style>;
using Clock = std::chrono::steady_clock;
constexpr I unpriced = std::numeric_limits<I>::max();

struct BinaryPrice {
    const std::vector<std::vector<std::pair<int,I>>>& neighbors;
    const int n;
    const I target;
    const Clock::time_point deadline;

    void fix(int i, bool one, std::vector<char>& free, std::vector<I>& field, I& base) const {
        free[i] = 0;
        if (one) {
            base += field[i];
            for (auto [j,w] : neighbors[i]) if (free[j]) field[j] += w;
        }
    }

    // Both substitutions preserve an optimum of the binary upper envelope.
    I price(std::vector<char> free, std::vector<I> field, I base, int depth, I inherited) const {
        if (Clock::now() >= deadline) return inherited;
        bool changed;
        do {
            changed = false;
            for (int i = 0; i < n; ++i) if (free[i]) {
                I lower = field[i], upper = field[i];
                for (auto [j,w] : neighbors[i]) if (free[j]) {
                    if (w < 0) lower += w; else upper += w;
                }
                if (upper <= 0 || lower >= 0) {
                    fix(i, upper > 0, free, field, base);
                    changed = true;
                }
            }
        } while (changed);
        std::vector<int> index(n,-1), nodes;
        I cheap2 = 2*base;
        for (int i = 0; i < n; ++i) if (free[i]) {
            index[i] = static_cast<int>(nodes.size());
            nodes.push_back(i);
            I field2 = 2*field[i];
            for (auto [j,w] : neighbors[i]) if (free[j] && w > 0) field2 += w;
            cheap2 += std::max<I>(0,field2);
        }
        I upper = std::min(inherited, cheap2/2);
        if (upper <= target || nodes.empty()) return upper;

        // Lift y and 1-y to independent literals. The lifted objective equals
        // 4F on complementary literals. Each positive product uses an
        // undirected edge since 2ab = a+b-|a-b|.
        const int m = static_cast<int>(nodes.size()), source = 2*m, sink = source+1;
        optrot1d::fusion_detail::Flow flow(sink+1);
        std::vector<I> unary(2*m);
        I constant = 4*base;
        auto product = [&](int a, int b, I w) {
            unary[a] += w; unary[b] += w;
            flow.add(a,b,w,w);
        };
        for (int i : nodes) {
            const int a = index[i];
            constant += 2*field[i];
            unary[a] += 2*field[i]; unary[a+m] -= 2*field[i];
            for (auto [j,w] : neighbors[i]) if (j>i && free[j]) {
                const int b = index[j];
                if (w > 0) {
                    constant += 2*w;
                    unary[a+m] -= 2*w; unary[b+m] -= 2*w;
                    product(a,b,w); product(a+m,b+m,w);
                } else {
                    unary[a] += 2*w; unary[b] += 2*w;
                    product(a,b+m,-w); product(a+m,b,-w);
                }
            }
        }
        for (int i = 0; i < 2*m; ++i) {
            if (unary[i]>0) { constant += unary[i]; flow.add(source,i,unary[i]); }
            if (unary[i]<0) flow.add(i,sink,-unary[i]);
        }
        double value = 0.;
        const auto side = flow.cut(source,sink,&value);
        upper = std::min(upper,(constant-static_cast<I>(value))/4);
        if (!depth || upper<=target) return upper;
        int pivot = -1;
        I largest = -1;
        for (int i : nodes) if (side[index[i]] == side[index[i]+m]) {
            I mass = 0;
            for (auto [j,w] : neighbors[i]) if (free[j]) mass += std::abs(w);
            if (mass>largest) { largest=mass; pivot=i; }
        }
        if (pivot<0) return upper;
        free[pivot]=0;
        I left = price(free,field,base,depth-1,upper);
        if (left>=upper) return upper;
        fix(pivot,true,free,field,base);
        return std::max(left,price(std::move(free),std::move(field),base,depth-1,upper));
    }
};

struct GroupPrice {
    const BinaryPrice& binary;
    const int s,v,k;
    const I *query,*constants,*fields,*corrections;
    I* result;

    void run(size_t begin, size_t end, I parent) const {
        I upper = parent;
        if (Clock::now() < binary.deadline) {
            const int n = binary.n;
            std::vector<I> field(n,std::numeric_limits<I>::min());
            I base = std::numeric_limits<I>::min();
            // y_j is nonnegative, so the coordinatewise envelope covers
            // every exceptional label in this group simultaneously.
            for (size_t p=begin; p<end; ++p) {
                const auto q=query[3*p+2];
                base=std::max(base,constants[(size_t(s)*n+v)*k+q]);
                const I* row=corrections+(size_t(v)*k+q)*n;
                for (int j=0;j<n;++j) field[j]=std::max(field[j],row[j]);
            }
            for (int j=0;j<n;++j) field[j]+=fields[size_t(s)*n+j];
            std::vector<char> free(n,1); free[v]=0;
            upper=binary.price(std::move(free),std::move(field),base,end-begin==1 ? 16 : 0,parent);
            if (upper>binary.target && end-begin>1 && Clock::now()<binary.deadline) {
                auto mid=begin+(end-begin)/2;
                run(begin,mid,upper); run(mid,end,upper);
                return;
            }
        }
        std::fill(result+begin,result+end,upper);
    }
};

py::array_t<I> escape_bounds(const Array& pair, const Array& fields, const Array& constants,
                             const Array& corrections, const Array& queries, I target,
                             double seconds, int workers) {
    if (pair.ndim()!=2 || fields.ndim()!=2 || constants.ndim()!=3 || corrections.ndim()!=3 ||
        queries.ndim()!=2 || queries.shape(1)!=3 || !(seconds>=0.) || workers<1)
        throw std::invalid_argument("invalid fusion price inputs");
    int n=pair.shape(0), k=fields.shape(0);
    if (n<1 || k<1 || pair.shape(1)!=n || fields.shape(1)!=n || constants.shape(0)!=k ||
        constants.shape(1)!=n || constants.shape(2)!=k || corrections.shape(0)!=n ||
        corrections.shape(1)!=k || corrections.shape(2)!=n)
        throw std::invalid_argument("incompatible fusion price tables");
    auto magnitude=[](const Array& a) {
        long double value=0;
        for (py::ssize_t i=0;i<a.size();++i)
            value=std::max(value,std::abs(static_cast<long double>(a.data()[i])));
        return value;
    };
    // Every integral residual capacity, total flow and accumulated score
    // must fit exactly in binary64, including on recursive restrictions.
    if (64*(magnitude(constants)+n*(magnitude(fields)+magnitude(corrections))+
            static_cast<long double>(n)*n*magnitude(pair))>=std::ldexp(1.L,50))
        throw std::overflow_error("fusion capacities exceed the exact-integer range");
    std::vector<std::vector<std::pair<int,I>>> neighbors(n);
    auto weights=pair.unchecked<2>();
    for (int i=0;i<n;++i) {
        if (weights(i,i)) throw std::invalid_argument("nonzero fusion diagonal");
        for (int j=i+1;j<n;++j) {
            I w=weights(i,j);
            if (w!=weights(j,i)) throw std::invalid_argument("asymmetric fusion coefficients");
            if (w) { neighbors[i].push_back({j,w}); neighbors[j].push_back({i,w}); }
        }
    }
    std::vector<size_t> starts;
    const I* qs=queries.data();
    const size_t count=queries.shape(0);
    for (size_t p=0;p<count;++p) {
        auto s=qs[3*p], v=qs[3*p+1], q=qs[3*p+2];
        if (s<0 || s>=k || v<0 || v>=n || q<0 || q>=k ||
            (p && std::lexicographical_compare(qs+3*p,qs+3*p+3,qs+3*p-3,qs+3*p)))
            throw std::invalid_argument("invalid or unsorted fusion query");
        if (!p || s!=qs[3*p-3] || v!=qs[3*p-2]) starts.push_back(p);
    }
    starts.push_back(count);
    py::array_t<I> result(static_cast<py::ssize_t>(count));
    I* out=result.mutable_data();
    const auto now=Clock::now();
    const auto limit=std::chrono::duration<double>(Clock::time_point::max()-now).count();
    auto until=seconds>=limit ? Clock::time_point::max() :
        now+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    BinaryPrice binary{neighbors,n,target,until};
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic,8) num_threads(workers)
        for (int i=0;i<static_cast<int>(starts.size())-1;++i) {
            auto first=starts[i];
            GroupPrice group{binary,int(qs[3*first]),int(qs[3*first+1]),k,qs,
                             constants.data(),fields.data(),corrections.data(),out};
            group.run(first,starts[i+1],unpriced);
        }
    }
    return result;
}
} // namespace

void bind_fusion_escapes(py::module_& m) {
    m.def("_fusion_escape_upper",&escape_bounds);
}
