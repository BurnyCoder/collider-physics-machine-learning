// Standalone reference for reports/reviews/probe-check-plan.md. Input columns are
// row, R0, count, then (E, px, py, pz) for each constituent. No extra physics cuts.
// https://github.com/jdthaler/Nsubjettiness and https://arxiv.org/abs/1011.2268
#include <fastjet/ClusterSequence.hh>
#include <fastjet/contrib/Nsubjettiness.hh>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using Jet = fastjet::PseudoJet;
using Values = std::array<double, 3>;
Values measure(const std::vector<Jet>& particles, double radius);

// Two equal-pT particles straddling the azimuth branch cut have one E-scheme
// axis between them. Each is distance a from it. Two axes capture both particles.
bool analytic_check() {
    const double a = 0.2;
    const double x = -std::cos(a), y = std::sin(a);
    for (double r : {0.4, 0.8}) {
        const auto result = measure({Jet(x, y, 0, 1), Jet(x, -y, 0, 1)}, r);
        if (std::abs(result[0] - a/r) > 1e-12 || result[1] != 0 || result[2] != 0) return false;
        // Changing the overall momentum unit must leave this normalized measure unchanged.
        const auto scaled = measure({Jet(7*x, 7*y, 0, 7), Jet(7*x, -7*y, 0, 7)}, r);
        if (std::abs(scaled[0] - a/r) > 1e-12) return false;
    }
    return true;
}

int main() {
    fastjet::ClusterSequence::set_fastjet_banner_stream(nullptr);
    if (!analytic_check()) {
        std::cerr << "FastJet analytic comparison failed\n";
        return 2;
    }
    std::cout << std::setprecision(17);
    int position = 0;
    while (std::cin >> std::ws && !std::cin.eof()) {
        double radius;
        int n, row;
        if (!(std::cin >> row >> radius >> n) || row != position || n < 1 || n > 128 ||
            (radius != 0.8 && radius != 0.4)) return 3;
        std::vector<Jet> particles;
        for (int i = 0; i < n; ++i) {
            double e, px, py, pz;
            if (!(std::cin >> e >> px >> py >> pz) || !std::isfinite(e+px+py+pz)) return 4;
            particles.emplace_back(px, py, pz, e);
        }
        const auto values = measure(particles, radius);
        std::cout << row;
        for (double tau : values) {
            if (!std::isfinite(tau) || tau < 0) return 5;
            std::cout << ' ' << tau;
        }
        std::cout << '\n';
        ++position;
    }
    return position && std::cin.eof() && std::cout.good() ? 0 : 6;
}

// FastJet's join keeps the supplied particles. KT_Axes uses exclusive kt,
// E-scheme recombination and no subsequent minimization of the axes.
Values measure(const std::vector<Jet>& particles, double radius) {
    namespace fc = fastjet::contrib;
    const auto jet = fastjet::join(particles);
    Values values{};
    for (int n = 1; n <= 3; ++n) {
        const fc::Nsubjettiness tau(n, fc::KT_Axes(), fc::NormalizedMeasure(1., radius));
        values[n-1] = tau.result(jet);
        // Check the normalization and periodic distances independently, keeping
        // FastJet's chosen axes. Trivial jets can return fewer than n real axes.
        if (static_cast<int>(particles.size()) > n) {
            const auto axes = tau.currentAxes();
            if (static_cast<int>(axes.size()) != n) throw std::runtime_error("Missing axes");
            double sum = 0, total = 0;
            for (const auto& p : particles) {
                double d = std::numeric_limits<double>::infinity();
                for (const auto& axis : axes) {
                    const double dp = std::remainder(p.phi() - axis.phi(), 2*std::acos(-1.));
                    d = std::min(d, std::hypot(p.rap()-axis.rap(), dp));
                }
                sum += p.pt() * d;
                total += p.pt();
            }
            if (!(total > 0) || std::abs(sum/(radius * total) - values[n-1]) > 1e-10)
                throw std::runtime_error("FastJet and direct normalized distance disagree");
        } else if (values[n-1] != 0.) throw std::runtime_error("Unresolved trivial jet");
    }
    return values;
}
